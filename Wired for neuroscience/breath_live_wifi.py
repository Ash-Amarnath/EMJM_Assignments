import argparse
import queue
import socket
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


class BreathDashboardApp:
    def __init__(self, port: int = 5005):
        self.port = port

        self.queue = queue.Queue(maxsize=4096)
        self.stop_event = threading.Event()

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.settimeout(0.15)

        self.win_len = 400
        self.t_buf = deque(maxlen=self.win_len)
        self.raw_buf = deque(maxlen=self.win_len)
        self.filt_buf = deque(maxlen=self.win_len)
        self.vel_buf = deque(maxlen=self.win_len)
        self.cal_sig_buf = deque(maxlen=self.win_len)

        # Preprocessing state
        self.ema_fast = 0.0
        self.ema_slow = 0.0
        self.ema_vel = 0.0
        self.prev_filt = 0.0
        self.has_prev = False

        # Step 1: Calibration trial collection (10 trials: 3s INHALE + 3s EXHALE)
        self.total_trials = 10
        self.inhale_duration = 3.0
        self.exhale_duration = 3.0
        self.trial_duration = self.inhale_duration + self.exhale_duration

        self.calib_required = True
        self.calib_active = True
        self.trial_idx = 0
        self.trial_start = time.time()

        self.trial_inhale_filt = []
        self.trial_exhale_filt = []
        self.cal_records = []
        self.trial_summaries = []

        # Step 2: Individual calibrated metrics (oriented for corrected inhale/exhale)
        self.baseline_mean = 0.0
        self.baseline_std = 0.02
        self.inhale_mean = 1.0
        self.exhale_mean = -1.0
        self.th_inhale = 0.30
        self.th_exhale = -0.30
        self.polarity = -1.0

        # Step 3: Prediction model & physiological breath cycle rules
        self.ml_clf = None
        self.ml_trained = False
        self.class_stats = {}

        self.current_label = "CALIBRATION REQUIRED"
        self.candidate_label = "REST"
        self.candidate_since = None
        self.min_phase_sec = 0.85
        self.min_cycle_sec = 1.80
        self.refractory_sec = 0.45
        self.confidence = 0.0

        self.active_phase = "REST"
        self.phase_start_t = None
        self.last_transition_t = 0.0
        self.completed_inhale_dur = None
        self.completed_exhale_dur = None

        self.breath_count = 0
        self.breath_cycle_times = deque(maxlen=40)
        self.last_cycle_duration = 0.0
        self.bpm = 0.0

        # Network telemetry
        self.packet_total = 0
        self.pkt_times = deque(maxlen=150)
        self.last_pkt_time = None
        self.board_ip = "Waiting..."

    def _rx_loop(self):
        t0 = time.time()
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(256)
                self.board_ip = addr[0]
                text = data.decode("utf-8", errors="ignore").strip()
                parts = text.split(",")
                if len(parts) >= 3:
                    val = float(parts[2])
                    now = time.time()
                    self.packet_total += 1
                    self.pkt_times.append(now)
                    self.last_pkt_time = now
                    try:
                        self.queue.put_nowait((now - t0, val, now))
                    except queue.Full:
                        try:
                            self.queue.get_nowait()
                            self.queue.put_nowait((now - t0, val, now))
                        except queue.Empty:
                            pass
            except socket.timeout:
                continue
            except (OSError, ValueError):
                continue

    def _compute_raw_features(self, raw_val: float):
        if not self.has_prev:
            self.ema_fast = raw_val
            self.ema_slow = raw_val
            self.prev_filt = 0.0
            self.ema_vel = 0.0
            self.has_prev = True

        self.ema_fast = 0.82 * self.ema_fast + 0.18 * raw_val
        self.ema_slow = 0.990 * self.ema_slow + 0.010 * raw_val
        filt_val = self.ema_fast - self.ema_slow

        inst_vel = (filt_val - self.prev_filt) * 50.0
        self.prev_filt = filt_val
        self.ema_vel = 0.76 * self.ema_vel + 0.24 * inst_vel

        recent_filt = np.array(list(self.filt_buf)[-25:] + [filt_val], dtype=float)
        win_rms = float(np.sqrt(np.mean(recent_filt ** 2)))
        win_ptp = float(np.ptp(recent_filt))
        return filt_val, self.ema_vel, win_rms, win_ptp

    def _preprocess_with_metrics(self, filt_val: float, vel_val: float, win_rms: float, win_ptp: float):
        scale = max(self.baseline_std, 1e-4)
        cal_val = float(np.clip((filt_val - self.baseline_mean) / scale, -4.0, 4.0))
        feat_vec = np.array([
            cal_val,
            float(np.clip((vel_val / scale) * 0.25, -3.5, 3.5)),
            float(np.clip(win_rms / scale, 0.0, 4.0)),
            float(np.clip(win_ptp / scale, 0.0, 4.0)),
        ], dtype=float)
        return cal_val, feat_vec

    def _compute_calibration_metrics_and_model(self):
        all_filt = [r[0] for r in self.cal_records]
        if len(all_filt) >= 10:
            arr = np.array(all_filt, dtype=float)
            self.baseline_mean = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            std_est = float(np.std(arr))
            self.baseline_std = max(iqr * 0.74, std_est * 0.65, 0.0025)

        inh_mean_raw = float(np.mean(self.trial_inhale_filt)) if self.trial_inhale_filt else self.baseline_mean - self.baseline_std
        exh_mean_raw = float(np.mean(self.trial_exhale_filt)) if self.trial_exhale_filt else self.baseline_mean + self.baseline_std

        scale = max(self.baseline_std, 1e-4)
        self.inhale_mean = (inh_mean_raw - self.baseline_mean) / scale
        self.exhale_mean = (exh_mean_raw - self.baseline_mean) / scale

        # Match corrected sign (inhale -> +, exhale -> -) while adapting to actual trial data
        self.polarity = -1.0 if self.inhale_mean >= self.exhale_mean else 1.0

        inh_mag = abs(self.inhale_mean)
        exh_mag = abs(self.exhale_mean)
        self.th_inhale = max(0.18, 0.45 * inh_mag)
        self.th_exhale = -max(0.18, 0.45 * exh_mag)

        X_list = []
        y_list = []
        for f_val, v_val, r_val, p_val, lbl in self.cal_records:
            c_val, f_vec = self._preprocess_with_metrics(f_val, v_val, r_val, p_val)
            f_vec[0] = c_val * self.polarity
            f_vec[1] = f_vec[1] * self.polarity
            X_list.append(f_vec)
            y_list.append(lbl)

        if len(X_list) >= 15:
            X_norm = np.array(X_list, dtype=float)
            y_arr = np.array(y_list, dtype=str)

            self.class_stats = {}
            for cls_name in np.unique(y_arr):
                sub = X_norm[y_arr == cls_name]
                self.class_stats[cls_name] = {
                    "mean": np.mean(sub, axis=0),
                    "std": np.maximum(np.std(sub, axis=0), 0.25),
                }

            if HAS_SKLEARN and len(np.unique(y_arr)) >= 2:
                try:
                    pipe = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=400, class_weight="balanced")
                    )
                    pipe.fit(X_norm, y_arr)
                    self.ml_clf = pipe
                    self.ml_trained = True
                except Exception:
                    self.ml_clf = None
                    self.ml_trained = False
            else:
                self.ml_clf = None
                self.ml_trained = False

        self.calib_required = False
        self.calib_active = False
        self.current_label = "REST"
        self.candidate_label = "REST"
        self.candidate_since = time.time()
        self.active_phase = "REST"
        self.phase_start_t = time.time()

    def _predict_live(self, cal_val: float, feat_vec: np.ndarray, now: float):
        oriented_val = cal_val * self.polarity
        oriented_feat = feat_vec.copy()
        oriented_feat[0] = oriented_val
        oriented_feat[1] = feat_vec[1] * self.polarity

        if self.ml_trained and self.ml_clf is not None:
            probs = self.ml_clf.predict_proba(oriented_feat.reshape(1, -1))[0]
            classes = list(self.ml_clf.classes_)
            best_idx = int(np.argmax(probs))
            ml_label = str(classes[best_idx])
            conf = float(probs[best_idx])

            if oriented_val >= self.th_inhale and ml_label == "INHALE":
                raw_pred = "INHALE"
            elif oriented_val <= self.th_exhale and ml_label == "EXHALE":
                raw_pred = "EXHALE"
            elif abs(oriented_val) < min(self.th_inhale, abs(self.th_exhale)) * 0.70:
                raw_pred = "REST"
            else:
                raw_pred = ml_label
        else:
            if oriented_val >= self.th_inhale:
                raw_pred = "INHALE"
            elif oriented_val <= self.th_exhale:
                raw_pred = "EXHALE"
            else:
                raw_pred = "REST"

            if raw_pred in self.class_stats:
                st = self.class_stats[raw_pred]
                z_dist = float(np.linalg.norm((oriented_feat - st["mean"]) / st["std"]))
                conf = float(np.clip(np.exp(-0.25 * z_dist), 0.35, 0.99))
            else:
                conf = float(np.clip(0.5 + 0.3 * abs(oriented_val), 0.35, 0.95))

        if raw_pred != self.candidate_label:
            self.candidate_label = raw_pred
            self.candidate_since = now
        elif self.candidate_since is not None and (now - self.candidate_since) >= self.min_phase_sec:
            self.current_label = raw_pred

        return self.current_label, conf, oriented_val

    def _update_breath_cycle(self, pred_label: str, now: float):
        if self.phase_start_t is None:
            self.phase_start_t = now

        if pred_label != self.active_phase and (now - self.last_transition_t) >= self.refractory_sec:
            prev_phase = self.active_phase
            phase_dur = now - self.phase_start_t

            if prev_phase == "INHALE" and phase_dur >= self.min_phase_sec:
                self.completed_inhale_dur = phase_dur
                if self.completed_exhale_dur is not None:
                    cycle_dur = self.completed_inhale_dur + self.completed_exhale_dur
                    if cycle_dur >= self.min_cycle_sec:
                        self._record_completed_breath(cycle_dur, now)
                    self.completed_inhale_dur = None
                    self.completed_exhale_dur = None

            elif prev_phase == "EXHALE" and phase_dur >= self.min_phase_sec:
                self.completed_exhale_dur = phase_dur
                if self.completed_inhale_dur is not None:
                    cycle_dur = self.completed_inhale_dur + self.completed_exhale_dur
                    if cycle_dur >= self.min_cycle_sec:
                        self._record_completed_breath(cycle_dur, now)
                    self.completed_inhale_dur = None
                    self.completed_exhale_dur = None

            self.active_phase = pred_label
            self.phase_start_t = now
            self.last_transition_t = now

    def _record_completed_breath(self, cycle_dur: float, now: float):
        self.breath_count += 1
        self.last_cycle_duration = cycle_dur
        self.breath_cycle_times.append(now)

        recent = [t for t in self.breath_cycle_times if now - t <= 60.0]
        if len(recent) >= 2:
            span = recent[-1] - recent[0]
            if span > 0:
                self.bpm = (len(recent) - 1) * 60.0 / span
        elif cycle_dur > 0:
            self.bpm = 60.0 / cycle_dur

    def _step_calibration(self, filt_val: float, vel_val: float, win_rms: float, win_ptp: float, now: float):
        elapsed = now - self.trial_start
        if elapsed < self.inhale_duration:
            guided_phase = "INHALE"
            self.trial_inhale_filt.append(filt_val)
            rem_in_sub = max(0.0, self.inhale_duration - elapsed)
        else:
            guided_phase = "EXHALE"
            self.trial_exhale_filt.append(filt_val)
            rem_in_sub = max(0.0, self.trial_duration - elapsed)

        self.cal_records.append((filt_val, vel_val, win_rms, win_ptp, guided_phase))
        self.current_label = f"TRIAL {self.trial_idx + 1}/{self.total_trials}: {guided_phase} ({rem_in_sub:.1f}s)"
        self.confidence = min(elapsed / self.trial_duration, 1.0)

        if elapsed >= self.trial_duration:
            inh_arr = np.array(self.trial_inhale_filt) if self.trial_inhale_filt else np.array([0.0])
            exh_arr = np.array(self.trial_exhale_filt) if self.trial_exhale_filt else np.array([0.0])
            self.trial_summaries.append({
                "trial": self.trial_idx + 1,
                "inh_mean": float(np.mean(inh_arr)),
                "exh_mean": float(np.mean(exh_arr)),
            })
            self.trial_idx += 1
            self.trial_inhale_filt = []
            self.trial_exhale_filt = []
            self.trial_start = now

            if self.trial_idx >= self.total_trials:
                self._compute_calibration_metrics_and_model()

    def start_calibration(self, _event=None):
        self.calib_required = True
        self.calib_active = True
        self.trial_idx = 0
        self.trial_start = time.time()
        self.trial_inhale_filt = []
        self.trial_exhale_filt = []
        self.cal_records = []
        self.trial_summaries = []
        self.ml_clf = None
        self.ml_trained = False

        self.active_phase = "REST"
        self.phase_start_t = time.time()
        self.completed_inhale_dur = None
        self.completed_exhale_dur = None
        self.breath_count = 0
        self.breath_cycle_times.clear()
        self.last_cycle_duration = 0.0
        self.bpm = 0.0
        self.current_label = f"TRIAL 1/{self.total_trials}: INHALE (3.0s)"

    def finish_calibration_early(self, _event=None):
        if len(self.cal_records) >= 10:
            self._compute_calibration_metrics_and_model()

    def run(self):
        rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        rx_thread.start()

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(13.8, 7.8), facecolor="#0f172a")
        fig.canvas.manager.set_window_title("ESP32 Wi-Fi Breath Cycle & ML Monitor")

        gs = fig.add_gridspec(
            3, 2,
            width_ratios=[2.55, 1.15],
            height_ratios=[1.5, 1.0, 1.15],
            left=0.06, right=0.97, top=0.90, bottom=0.11,
            wspace=0.22, hspace=0.42
        )

        ax_eeg = fig.add_subplot(gs[0:2, 0], facecolor="#111827")
        line_cal, = ax_eeg.plot([], [], color="#38bdf8", lw=2.2, label="Oriented Calibrated Signal (z-score)")
        line_vel, = ax_eeg.plot([], [], color="#f472b6", lw=1.1, alpha=0.8, label="Scaled Velocity")
        th_inh_line = ax_eeg.axhline(0.30, color="#22c55e", ls="--", lw=1.1, label="Inhale Threshold (+)")
        th_exh_line = ax_eeg.axhline(-0.30, color="#ef4444", ls="--", lw=1.1, label="Exhale Threshold (-)")
        ax_eeg.axhline(0.0, color="#64748b", ls=":", lw=0.9)

        ax_eeg.set_title("EEG-Style Live Breath Waveform & Learned Thresholds", fontsize=12.5, fontweight="bold", color="#f8fafc")
        ax_eeg.set_xlabel("Elapsed Time (s)", color="#cbd5e1")
        ax_eeg.set_ylabel("Calibrated Amplitude / Rate", color="#cbd5e1")
        ax_eeg.set_ylim(-3.2, 3.2)
        ax_eeg.grid(True, color="#1e293b", lw=0.8)
        ax_eeg.legend(loc="upper left", ncol=2, fontsize=8.3, facecolor="#1e293b", edgecolor="#334155")

        ax_bar = fig.add_subplot(gs[2, 0], facecolor="#111827")
        bars = ax_bar.barh(
            ["Signal Excursion", "ML Confidence", "Tempo (BPM/25)"],
            [0.0, 0.0, 0.0],
            color=["#22c55e", "#38bdf8", "#f59e0b"],
            height=0.55
        )
        ax_bar.set_xlim(0.0, 1.15)
        ax_bar.set_title("Graphical Live Report (Excursion, ML Confidence & BPM)", fontsize=11, fontweight="bold", color="#f8fafc")
        ax_bar.set_xlabel("Normalized Scale (0.0 to 1.0+)", color="#cbd5e1")
        ax_bar.grid(True, axis="x", color="#1e293b", lw=0.8)

        ax_guide = fig.add_subplot(gs[0:2, 1], facecolor="#1e293b")
        ax_guide.axis("off")
        ax_guide.set_title("10-Trial Calibration & Cycle Rule", fontsize=11.5, fontweight="bold", color="#38bdf8", loc="left", pad=8)
        guide_txt = ax_guide.text(0.03, 0.94, "", va="top", ha="left", fontsize=8.9, color="#e2e8f0", family="sans-serif", wrap=True)

        ax_num = fig.add_subplot(gs[2, 1], facecolor="#1e293b")
        ax_num.axis("off")
        ax_num.set_title("Numeric Live Report & Model State", fontsize=11, fontweight="bold", color="#4ade80", loc="left", pad=6)
        num_txt = ax_num.text(0.03, 0.90, "", va="top", ha="left", fontsize=8.6, color="#f1f5f9", family="monospace")

        banner = fig.suptitle(
            "BREATH MONITOR  |  CALIBRATION REQUIRED (10 TRIALS: 3s INHALE / 3s EXHALE)",
            fontsize=13, fontweight="bold", color="#fbbf24", y=0.965
        )

        ax_btn_cal = fig.add_axes([0.06, 0.015, 0.25, 0.048])
        ax_btn_fast = fig.add_axes([0.33, 0.015, 0.20, 0.048])
        btn_cal = Button(ax_btn_cal, "Restart 10-Trial Calibration", color="#2563eb", hovercolor="#1d4ed8")
        btn_fast = Button(ax_btn_fast, "Finish Calib Now", color="#059669", hovercolor="#047857")
        btn_cal.label.set_color("white")
        btn_fast.label.set_color("white")
        btn_cal.on_clicked(self.start_calibration)
        btn_fast.on_clicked(self.finish_calibration_early)

        def update(_frame):
            now = time.time()
            drained = 0
            oriented_now = 0.0
            while drained < 150:
                try:
                    t_rel, raw_val, pkt_now = self.queue.get_nowait()
                    filt_val, vel_val, win_rms, win_ptp = self._compute_raw_features(raw_val)
                    cal_val, feat_vec = self._preprocess_with_metrics(filt_val, vel_val, win_rms, win_ptp)

                    if self.calib_required:
                        self._step_calibration(filt_val, vel_val, win_rms, win_ptp, pkt_now)
                        oriented_now = cal_val * self.polarity
                    else:
                        pred_label, conf, oriented_now = self._predict_live(cal_val, feat_vec, pkt_now)
                        self.current_label = pred_label
                        self.confidence = conf
                        self._update_breath_cycle(pred_label, pkt_now)

                    self.t_buf.append(t_rel)
                    self.raw_buf.append(raw_val)
                    self.filt_buf.append(filt_val)
                    self.vel_buf.append(vel_val)
                    self.cal_sig_buf.append(oriented_now)
                    drained += 1
                except queue.Empty:
                    break

            recent_pkts = [t for t in self.pkt_times if now - t <= 2.0]
            pkt_hz = len(recent_pkts) / 2.0 if recent_pkts else 0.0
            is_live = (self.last_pkt_time is not None) and ((now - self.last_pkt_time) < 1.5)

            th_inh_line.set_ydata([self.th_inhale, self.th_inhale])
            th_exh_line.set_ydata([self.th_exhale, self.th_exhale])

            if len(self.t_buf) > 1:
                t_arr = np.array(self.t_buf)
                cal_arr = np.array(self.cal_sig_buf)
                vel_arr = (np.array(self.vel_buf) * self.polarity) / max(self.baseline_std * 2.0, 1e-4)
                vel_scaled = np.clip(vel_arr, -2.5, 2.5)

                line_cal.set_data(t_arr, cal_arr)
                line_vel.set_data(t_arr, vel_scaled)
                ax_eeg.set_xlim(t_arr[0], max(t_arr[-1], t_arr[0] + 2.0))

            cur_cal = self.cal_sig_buf[-1] if self.cal_sig_buf else 0.0
            effort_norm = min(abs(cur_cal) / 2.0, 1.0)
            bpm_norm = min(self.bpm / 25.0, 1.0)
            bars[0].set_width(effort_norm)
            bars[1].set_width(self.confidence)
            bars[2].set_width(bpm_norm)

            if "INHALE" in self.current_label:
                bars[0].set_color("#22c55e")
                banner.set_color("#4ade80")
            elif "EXHALE" in self.current_label:
                bars[0].set_color("#ef4444")
                banner.set_color("#f87171")
            else:
                bars[0].set_color("#38bdf8")
                banner.set_color("#fbbf24")

            banner.set_text(
                f"BREATH MONITOR  |  {self.current_label}  |  BREATHS: {self.breath_count}  |  BPM: {self.bpm:.1f}"
            )

            if self.calib_required:
                guide_body = (
                    "REQUIRED 10-TRIAL CALIBRATION\n"
                    "* 1 elongated INHALE (3.0s) + 1 elongated EXHALE (3.0s) per trial.\n"
                    "* Metrics -> Preprocess -> ML model fit solely from your 10 trials.\n"
                    f"* 1 Breath = valid Inhale + Exhale cycle (>= {self.min_cycle_sec:.1f}s)."
                )
            else:
                model_str = "LogReg + StandardScaler" if self.ml_trained else "Calibrated Gaussian + Thresholds"
                pol_str = "+1 (Direct)" if self.polarity >= 0 else "-1 (Flipped)"
                guide_body = (
                    f"Calibration Complete ({model_str})\n"
                    f"* Polarity: {pol_str}\n"
                    f"* Thresholds: Inhale={self.th_inhale:+.2f} | Exhale={self.th_exhale:+.2f}\n"
                    "* 1 Breath = completed Inhale (>=0.85s) + Exhale (>=0.85s) cycle."
                )

            if self.trial_summaries:
                last_few = self.trial_summaries[-4:]
                hist_lines = [
                    f"  T{s['trial']:02d}: inh={s['inh_mean']:+.4f} exh={s['exh_mean']:+.4f}"
                    for s in last_few
                ]
                guide_body += "\nLearned Trial Means (last 4):\n" + "\n".join(hist_lines)

            guide_txt.set_text(guide_body)

            raw_now = self.raw_buf[-1] if self.raw_buf else 0.0
            filt_now = self.filt_buf[-1] if self.filt_buf else 0.0
            cyc_str = f"{self.last_cycle_duration:.1f}s" if self.last_cycle_duration > 0 else "--"

            num_txt.set_text(
                f"Link      : {'LIVE (' + self.board_ip + ')' if is_live else 'NO PACKETS'}\n"
                f"Rate/Pkts : {pkt_hz:4.1f} Hz | Total: {self.packet_total}\n"
                f"Raw/Filt  : {raw_now:+.4f} / {filt_now:+.4f}\n"
                f"Cal Sig   : {cur_cal:+.2f} z | Conf: {self.confidence*100:4.0f}%\n"
                f"Breaths   : {self.breath_count:2d} (Cycle: {cyc_str})\n"
                f"Resp Rate : {self.bpm:4.1f} BPM"
            )

            return [line_cal, line_vel, th_inh_line, th_exh_line, *bars, guide_txt, num_txt, banner]

        _anim = FuncAnimation(fig, update, interval=40, blit=False, cache_frame_data=False)
        try:
            plt.show()
        finally:
            self.stop_event.set()
            self.sock.close()


def main():
    parser = argparse.ArgumentParser(description="Wi-Fi Breath Cycle & ML Monitor")
    parser.add_argument("--port", type=int, default=5005, help="UDP port to receive ESP32 packets")
    args = parser.parse_args()

    app = BreathDashboardApp(port=args.port)
    app.run()


if __name__ == "__main__":
    main()