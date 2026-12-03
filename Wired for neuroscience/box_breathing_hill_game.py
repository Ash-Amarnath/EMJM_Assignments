import argparse
import math
import queue
import socket
import threading
import time
from collections import deque
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Ellipse, Polygon
from matplotlib.widgets import Button
import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


CALM_QUOTES = [
    "Soften your shoulders. Let each breath arrive without rush.",
    "Breathing takes time; let your chest rise and settle naturally.",
    "Inhale quiet light, exhale what no longer needs to stay.",
    "Steady, unhurried breaths help your nervous system unwind.",
    "Follow the airplane gently, one calm hill at a time.",
    "A peaceful rhythm grows naturally when you stop forcing it.",
]


class FluentLunarBreathGame:
    def __init__(self, port: int = 5005):
        self.port = port

        self.rx_queue: queue.Queue[float] = queue.Queue(maxsize=8192)
        self.stop_event = threading.Event()

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.settimeout(0.02)

        # States: "IDLE_PRECAL" | "CALIBRATING" | "READY_TO_PLAY" | "PLAYING" | "FINISHED"
        self.state = "IDLE_PRECAL"
        self.session_minutes = 2.0
        self.play_duration_sec = self.session_minutes * 60.0
        self.play_start_time = 0.0

        # Box breathing game cycle: 2s inhale climb, 2s hilltop pause, 2s exhale descent, 2s valley pause
        self.t_inhale = 2.0
        self.t_hold_top = 2.0
        self.t_exhale = 2.0
        self.t_hold_bot = 2.0
        self.cycle_len = self.t_inhale + self.t_hold_top + self.t_exhale + self.t_hold_bot

        # Scrolling timeline window
        self.view_span_sec = 10.0
        self.pacer_offset = 3.3
        self.bike_offset = 1.6
        self.scroll_time = 0.0
        self.last_frame_t = time.monotonic()

        # White dotted contrail for airplane
        self.plane_trail_t: deque[float] = deque(maxlen=110)
        self.plane_trail_y: deque[float] = deque(maxlen=110)

        # Signal preprocessing state
        self.ema_fast = 0.0
        self.ema_slow = 0.0
        self.has_ema = False
        self.prev_filt = 0.0
        self.ema_vel = 0.0
        self.filt_hist: deque[float] = deque(maxlen=100)

        self.latest_raw = 0.0
        self.latest_filt = 0.0
        self.latest_cal = 0.0
        self.latest_vel = 0.0

        # Step 1: 3-Trial Calibration collection (3.0s INHALE + 3.0s EXHALE)
        self.total_cal_trials = 3
        self.cal_inh_dur = 3.0
        self.cal_exh_dur = 3.0
        self.cal_trial_len = self.cal_inh_dur + self.cal_exh_dur
        self.cal_trial_idx = 0
        self.cal_trial_start = 0.0
        self.cal_samples: list[tuple[float, float, float, str]] = []
        self.cal_inh_vals: list[float] = []
        self.cal_exh_vals: list[float] = []

        # Step 2: Individual calibrated metrics (oriented for corrected inhale/exhale)
        self.calibrated = False
        self.polarity = -1.0
        self.baseline_center = 0.0
        self.baseline_scale = 0.02
        self.th_inhale = 0.25
        self.th_exhale = -0.25

        # Step 3: ML classifier & physiological persistence
        self.ml_clf: Any = None
        self.ml_trained = False
        self.class_centroids = {
            "INHALE": np.array([1.0, 0.2, 0.2], dtype=float),
            "EXHALE": np.array([-1.0, -0.2, 0.2], dtype=float),
            "REST": np.array([0.0, 0.0, 0.05], dtype=float),
        }

        self.confirmed_label = "REST"
        self.candidate_label = "REST"
        self.candidate_since = 0.0
        self.min_phase_persistence = 0.85
        self.live_conf = 0.5

        self.user_elev = 0.0
        self.score = 0.0
        self.streak = 0
        self.best_streak = 0
        self.harmony_hist: deque[float] = deque(maxlen=300)
        self.harmony_pct = 0.0
        self.cycles_done = 0
        self.last_cycle_idx = 0

        self.quote_idx = 0
        self.last_quote_t = time.monotonic()

        # Network telemetry
        self.packet_total = 0
        self.pkt_times: deque[float] = deque(maxlen=200)
        self.has_pkt = False
        self.last_pkt_t = 0.0
        self.board_ip = "Waiting..."

    def terrain_height_at_time(self, t_abs: float) -> float:
        tm = t_abs % self.cycle_len
        if tm < self.t_inhale:
            u = tm / self.t_inhale
            return 0.5 - 0.5 * math.cos(math.pi * u)
        if tm < self.t_inhale + self.t_hold_top:
            return 1.0
        if tm < self.t_inhale + self.t_hold_top + self.t_exhale:
            u = (tm - (self.t_inhale + self.t_hold_top)) / self.t_exhale
            return 0.5 + 0.5 * math.cos(math.pi * u)
        return 0.0

    def phase_info_at_time(self, t_abs: float) -> tuple[str, str, float]:
        tm = t_abs % self.cycle_len
        if tm < self.t_inhale:
            return "INHALE: FOLLOW AIRPLANE UP", "INHALE", self.t_inhale - tm
        if tm < self.t_inhale + self.t_hold_top:
            return "PAUSE TOP: CRUISE HILLTOP", "REST", (self.t_inhale + self.t_hold_top) - tm
        if tm < self.t_inhale + self.t_hold_top + self.t_exhale:
            return "EXHALE: FOLLOW AIRPLANE DOWN", "EXHALE", (self.t_inhale + self.t_hold_top + self.t_exhale) - tm
        return "PAUSE BOTTOM: REST IN VALLEY", "REST", self.cycle_len - tm

    def _rx_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(256)
                self.board_ip = addr[0]
                parts = data.decode("utf-8", errors="ignore").strip().split(",")
                if len(parts) >= 3:
                    val = float(parts[2])
                    now_m = time.monotonic()
                    self.packet_total += 1
                    self.pkt_times.append(now_m)
                    self.last_pkt_t = now_m
                    self.has_pkt = True
                    try:
                        self.rx_queue.put_nowait(val)
                    except queue.Full:
                        try:
                            self.rx_queue.get_nowait()
                            self.rx_queue.put_nowait(val)
                        except queue.Empty:
                            pass
            except TimeoutError:
                continue
            except (OSError, ValueError):
                continue

    def _extract_raw_metrics(self, raw_val: float) -> tuple[float, float, float]:
        if not self.has_ema:
            self.ema_fast = raw_val
            self.ema_slow = raw_val
            self.prev_filt = 0.0
            self.ema_vel = 0.0
            self.has_ema = True

        self.ema_fast = 0.85 * self.ema_fast + 0.15 * raw_val
        self.ema_slow = 0.993 * self.ema_slow + 0.007 * raw_val
        filt = self.ema_fast - self.ema_slow

        inst_vel = (filt - self.prev_filt) * 50.0
        self.prev_filt = filt
        self.ema_vel = 0.80 * self.ema_vel + 0.20 * inst_vel

        self.filt_hist.append(filt)
        arr = np.array(list(self.filt_hist), dtype=float)
        local_std = float(np.std(arr)) if len(arr) >= 5 else 0.005

        if not self.calibrated and len(arr) >= 20:
            p85 = float(np.percentile(arr, 85))
            p15 = float(np.percentile(arr, 15))
            spread = max(abs(p85 - p15) * 0.5, 0.0035)
            self.baseline_scale = 0.92 * self.baseline_scale + 0.08 * spread
            self.baseline_center = float(np.median(arr))

        self.latest_raw = raw_val
        self.latest_filt = filt
        self.latest_vel = self.ema_vel
        return filt, self.ema_vel, local_std

    def _preprocess_features(self, filt: float, vel: float, local_std: float) -> tuple[float, np.ndarray]:
        scale = max(self.baseline_scale, 1e-4)
        cal_val = float(np.clip((filt - self.baseline_center) / scale, -3.5, 3.5))
        oriented_val = cal_val * self.polarity
        vel_norm = float(np.clip(((vel * self.polarity) / scale) * 0.25, -3.0, 3.0))
        std_norm = float(np.clip(local_std / scale, 0.0, 3.0))

        self.latest_cal = oriented_val
        feat = np.array([oriented_val, vel_norm, std_norm], dtype=float)
        return oriented_val, feat

    def _step_3_trial_calibration(self, filt: float, vel: float, local_std: float, now_m: float) -> None:
        if self.cal_trial_start <= 0.0:
            self.cal_trial_start = now_m

        elapsed = now_m - self.cal_trial_start
        if elapsed < self.cal_inh_dur:
            phase_label = "INHALE"
            self.cal_inh_vals.append(filt)
        else:
            phase_label = "EXHALE"
            self.cal_exh_vals.append(filt)

        self.cal_samples.append((filt, vel, local_std, phase_label))

        if elapsed >= self.cal_trial_len:
            self.cal_trial_idx += 1
            self.cal_trial_start = now_m

            if self.cal_trial_idx >= self.total_cal_trials:
                self._fit_from_metrics_then_train(now_m)
                self.state = "READY_TO_PLAY"

    def _fit_from_metrics_then_train(self, now_m: float) -> None:
        all_filt = list(self.cal_inh_vals) + list(self.cal_exh_vals)
        if len(all_filt) >= 10:
            arr = np.array(all_filt, dtype=float)
            self.baseline_center = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            std_v = float(np.std(arr))
            self.baseline_scale = max(iqr * 0.75, std_v * 0.65, 0.003)

        inh_m = float(np.mean(self.cal_inh_vals)) if self.cal_inh_vals else self.baseline_center - self.baseline_scale
        exh_m = float(np.mean(self.cal_exh_vals)) if self.cal_exh_vals else self.baseline_center + self.baseline_scale

        # Match corrected sign (inhale -> +, exhale -> -) while adapting to actual trial data
        self.polarity = -1.0 if inh_m >= exh_m else 1.0

        scale = max(self.baseline_scale, 1e-4)
        inh_z = abs((inh_m - self.baseline_center) / scale)
        exh_z = abs((exh_m - self.baseline_center) / scale)
        self.th_inhale = max(0.18, 0.42 * inh_z)
        self.th_exhale = -max(0.18, 0.42 * exh_z)

        x_list: list[np.ndarray] = []
        y_list: list[str] = []
        for f_val, v_val, s_val, lbl in self.cal_samples:
            _, f_vec = self._preprocess_features(f_val, v_val, s_val)
            x_list.append(f_vec)
            y_list.append(lbl)

        if len(x_list) >= 15:
            x_mat = np.array(x_list, dtype=float)
            y_arr = np.array(y_list, dtype=str)

            for cls in ("INHALE", "EXHALE", "REST"):
                mask = y_arr == cls
                if np.any(mask):
                    self.class_centroids[cls] = np.mean(x_mat[mask], axis=0)

            if HAS_SKLEARN and len(np.unique(y_arr)) >= 2:
                try:
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=350, class_weight="balanced")
                    )
                    clf.fit(x_mat, y_arr)
                    self.ml_clf = clf
                    self.ml_trained = True
                except Exception:
                    self.ml_clf = None
                    self.ml_trained = False

        self.calibrated = True
        self.confirmed_label = "REST"
        self.candidate_label = "REST"
        self.candidate_since = now_m

    def _predict_and_smooth_motion(self, oriented_val: float, feat: np.ndarray, now_m: float) -> tuple[str, float]:
        if self.calibrated and self.ml_trained and self.ml_clf is not None:
            probs = self.ml_clf.predict_proba(feat.reshape(1, -1))[0]
            idx = int(np.argmax(probs))
            raw_cls = str(self.ml_clf.classes_[idx])
            conf = float(probs[idx])
        else:
            if oriented_val >= self.th_inhale:
                raw_cls = "INHALE"
            elif oriented_val <= self.th_exhale:
                raw_cls = "EXHALE"
            else:
                raw_cls = "REST"
            dists = {k: float(np.linalg.norm(feat - c)) for k, c in self.class_centroids.items()}
            conf = float(np.clip(1.0 / (1.0 + dists.get(raw_cls, 1.0)), 0.40, 0.99))

        if raw_cls != self.candidate_label:
            self.candidate_label = raw_cls
            self.candidate_since = now_m
        elif (now_m - self.candidate_since) >= self.min_phase_persistence:
            self.confirmed_label = raw_cls

        span = max(self.th_inhale - self.th_exhale, 0.45)
        target_elev = float(np.clip((oriented_val - self.th_exhale) / span, 0.0, 1.0))
        self.user_elev = 0.84 * self.user_elev + 0.16 * target_elev
        return self.confirmed_label, conf

    # --- UI callbacks ---
    def dec_duration(self, _event: Any = None) -> None:
        if self.state in ("IDLE_PRECAL", "READY_TO_PLAY", "FINISHED"):
            self.session_minutes = max(0.5, round(self.session_minutes - 0.5, 1))
            self.play_duration_sec = self.session_minutes * 60.0

    def inc_duration(self, _event: Any = None) -> None:
        if self.state in ("IDLE_PRECAL", "READY_TO_PLAY", "FINISHED"):
            self.session_minutes = min(10.0, round(self.session_minutes + 0.5, 1))
            self.play_duration_sec = self.session_minutes * 60.0

    def begin_3_trial_calibration(self, _event: Any = None) -> None:
        now_m = time.monotonic()
        self.state = "CALIBRATING"
        self.calibrated = False
        self.cal_trial_idx = 0
        self.cal_trial_start = now_m
        self.cal_samples = []
        self.cal_inh_vals = []
        self.cal_exh_vals = []
        self.ml_clf = None
        self.ml_trained = False
        self.plane_trail_t = deque(maxlen=110)
        self.plane_trail_y = deque(maxlen=110)
        self.scroll_time = 0.0
        self.last_frame_t = now_m

    def start_game_after_calibration(self, _event: Any = None) -> None:
        if self.state in ("READY_TO_PLAY", "FINISHED") and self.calibrated:
            now_m = time.monotonic()
            self.play_duration_sec = self.session_minutes * 60.0
            self.play_start_time = now_m
            self.state = "PLAYING"
            self.score = 0.0
            self.streak = 0
            self.best_streak = 0
            self.cycles_done = 0
            self.last_cycle_idx = 0
            self.harmony_hist = deque(maxlen=300)
            self.plane_trail_t = deque(maxlen=110)
            self.plane_trail_y = deque(maxlen=110)
            self.scroll_time = 0.0
            self.last_frame_t = now_m

    def end_session(self, _event: Any = None) -> None:
        if self.state in ("CALIBRATING", "PLAYING"):
            self.state = "FINISHED"

    def run(self) -> None:
        rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        rx_thread.start()

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(14.2, 8.0), facecolor="#13112b")
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title("Evening Moon Hills — Fluent Box Breathing Game")

        gs = fig.add_gridspec(
            2, 2,
            width_ratios=[2.68, 1.22],
            height_ratios=[3.35, 1.0],
            left=0.06, right=0.97, top=0.89, bottom=0.14,
            wspace=0.22, hspace=0.36
        )

        ax_track = fig.add_subplot(gs[0, 0], facecolor="#241b4b")
        ax_track.set_ylim(-0.22, 1.38)
        ax_track.set_xlabel("Scrolling Timeline (Seconds)", color="#e9d5ff")
        ax_track.set_ylabel("Elevation (0.0 to 1.0)", color="#e9d5ff")
        ax_track.set_title("Follow That Airplane Across the Green Moon Hills", fontsize=12.5, fontweight="bold", color="#fde68a")

        for y0, y1, col, alpha in [
            (-0.22, 0.15, "#f9a8d4", 0.30),
            (0.15, 0.50, "#c084fc", 0.28),
            (0.50, 0.88, "#6366f1", 0.32),
            (0.88, 1.40, "#1e1b4b", 0.45),
        ]:
            ax_track.axhspan(y0, y1, color=col, alpha=alpha, zorder=0)

        n_stars = 26
        star_offsets_x = np.linspace(0.4, self.view_span_sec - 0.5, n_stars)
        star_y = 0.88 + 0.35 * ((np.arange(n_stars) * 0.61 + 0.15) % 1.0)
        stars_scatter = ax_track.scatter(star_offsets_x, star_y, s=16, color="#fef08a", marker="*", alpha=0.85, zorder=1)

        moon_patch = Circle((0.0, 0.0), radius=0.14, facecolor="#fef08a", edgecolor="#fef9c3", lw=1.5, alpha=0.95, zorder=2)
        ax_track.add_patch(moon_patch)

        bg_poly = Polygon([[0.0, -0.22], [1.0, -0.22]], closed=True, facecolor="#15803d", edgecolor="none", alpha=0.45, zorder=2)
        fg_poly = Polygon([[0.0, -0.22], [1.0, -0.22]], closed=True, facecolor="#22c55e", edgecolor="none", alpha=0.88, zorder=3)
        ax_track.add_patch(bg_poly)
        ax_track.add_patch(fg_poly)
        hill_crest_line, = ax_track.plot([], [], color="#bbf7d0", lw=2.5, zorder=4)

        n_props = 18
        prop_step = self.view_span_sec / n_props
        flower_palette = ["#f472b6", "#facc15", "#38bdf8", "#fb923c", "#e879f9"]
        shrub_patches: list[Ellipse] = []
        flower_heads: list[Circle] = []
        flower_stems: list[Any] = []
        for idx in range(n_props):
            sh = Ellipse((0.0, 0.0), width=0.28, height=0.075, facecolor="#16a34a", edgecolor="#86efac", lw=0.8, zorder=5)
            ax_track.add_patch(sh)
            shrub_patches.append(sh)

            stem, = ax_track.plot([], [], color="#15803d", lw=1.4, zorder=5)
            head = Circle((0.0, 0.0), radius=0.034, facecolor=flower_palette[idx % len(flower_palette)],
                          edgecolor="#fffbeb", lw=0.6, zorder=6)
            ax_track.add_patch(head)
            flower_stems.append(stem)
            flower_heads.append(head)

        plane_trail_line, = ax_track.plot([], [], color="#ffffff", linestyle=":", linewidth=2.4, alpha=0.92, zorder=6)

        plane_body = Ellipse((0.0, 0.0), width=0.56, height=0.088, facecolor="#38bdf8", edgecolor="#ffffff", lw=1.3, zorder=8)
        plane_tail = Polygon([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], closed=True, facecolor="#bae6fd", edgecolor="#ffffff", lw=1.1, zorder=8)
        plane_wing = Polygon([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], closed=True, facecolor="#e0f2fe", edgecolor="#ffffff", lw=1.1, zorder=9)
        plane_win = Circle((0.0, 0.0), radius=0.018, facecolor="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=9)
        ax_track.add_patch(plane_body)
        ax_track.add_patch(plane_tail)
        ax_track.add_patch(plane_wing)
        ax_track.add_patch(plane_win)

        r_wheel = 0.042
        bike_w_left = Circle((0.0, 0.0), radius=r_wheel, facecolor="none", edgecolor="#fde047", lw=2.0, zorder=9)
        bike_w_right = Circle((0.0, 0.0), radius=r_wheel, facecolor="none", edgecolor="#fde047", lw=2.0, zorder=9)
        bike_frame, = ax_track.plot([], [], color="#fb7185", lw=2.1, zorder=9)
        bike_rider, = ax_track.plot([], [], color="#f472b6", lw=2.4, zorder=10)
        bike_head = Circle((0.0, 0.0), radius=0.028, facecolor="#fde68a", edgecolor="#ffffff", lw=1.1, zorder=11)
        ax_track.add_patch(bike_w_left)
        ax_track.add_patch(bike_w_right)
        ax_track.add_patch(bike_head)

        ax_hud = fig.add_subplot(gs[1, 0], facecolor="#1b1538")
        hud_bars = ax_hud.barh(["Harmony", "Streak"], [0.0, 0.0], color=["#4ade80", "#f472b6"], height=0.45)
        ax_hud.set_xlim(0.0, 1.0)
        ax_hud.set_title("Calm Flow Meter & Soothing Affirmation", fontsize=10.5, fontweight="bold", color="#fbcfe8")
        ax_hud.set_xlabel("Progress Scale (0.0 to 1.0)", color="#e9d5ff")
        quote_txt = ax_hud.text(
            0.35, 0.50, "", transform=ax_hud.transAxes,
            va="center", ha="left", fontsize=9.6, style="italic", color="#fef9c3", wrap=True
        )

        ax_side = fig.add_subplot(gs[:, 1], facecolor="#1e1840")
        ax_side.axis("off")
        ax_side.set_title("Live Input & Breath Readout", fontsize=11.5, fontweight="bold", color="#fde68a", loc="left", pad=8)
        side_txt = ax_side.text(0.03, 0.95, "", va="top", ha="left", fontsize=9.1, color="#f8fafc", family="monospace")

        top_banner = fig.suptitle(
            "EVENING MOON HILL CLIMB  |  STEP 1: 3-TRIAL CALIBRATION  |  STEP 2: START GAME",
            fontsize=13.0, fontweight="bold", color="#fde68a", y=0.965
        )

        ax_dec = fig.add_axes((0.06, 0.025, 0.06, 0.052))
        ax_inc = fig.add_axes((0.13, 0.025, 0.06, 0.052))
        ax_cal = fig.add_axes((0.21, 0.025, 0.17, 0.052))
        ax_start = fig.add_axes((0.39, 0.025, 0.17, 0.052))
        ax_end = fig.add_axes((0.57, 0.025, 0.11, 0.052))

        btn_dec = Button(ax_dec, "-0.5m", color="#4f46e5", hovercolor="#6366f1")
        btn_inc = Button(ax_inc, "+0.5m", color="#4f46e5", hovercolor="#6366f1")
        btn_cal = Button(ax_cal, "3-TRIAL CALIB", color="#0284c7", hovercolor="#0ea5e9")
        btn_start = Button(ax_start, "START GAME", color="#16a34a", hovercolor="#22c55e")
        btn_end = Button(ax_end, "END", color="#e11d48", hovercolor="#f43f5e")

        for b in (btn_dec, btn_inc, btn_cal, btn_start, btn_end):
            b.label.set_color("white")
            b.label.set_fontsize(9.0)
            b.label.set_fontweight("bold")

        btn_dec.on_clicked(self.dec_duration)
        btn_inc.on_clicked(self.inc_duration)
        btn_cal.on_clicked(self.begin_3_trial_calibration)
        btn_start.on_clicked(self.start_game_after_calibration)
        btn_end.on_clicked(self.end_session)

        t_grid = np.linspace(0.0, self.view_span_sec, 200)

        def update(_frame: Any) -> list[Any]:
            now_m = time.monotonic()
            dt = max(0.0, min(now_m - self.last_frame_t, 0.05))
            self.last_frame_t = now_m

            if (now_m - self.last_quote_t) >= 12.0:
                self.quote_idx = (self.quote_idx + 1) % len(CALM_QUOTES)
                self.last_quote_t = now_m
            quote_txt.set_text(f"\"{CALM_QUOTES[self.quote_idx]}\"")

            drained = 0
            while drained < 300:
                try:
                    raw_val = self.rx_queue.get_nowait()
                    filt, vel, local_std = self._extract_raw_metrics(raw_val)
                    if self.state == "CALIBRATING":
                        self._step_3_trial_calibration(filt, vel, local_std, now_m)
                    oriented_val, feat = self._preprocess_features(filt, vel, local_std)
                    self.confirmed_label, self.live_conf = self._predict_and_smooth_motion(oriented_val, feat, now_m)
                    drained += 1
                except queue.Empty:
                    break

            if self.calibrated and self.state in ("READY_TO_PLAY", "FINISHED"):
                btn_start.color = "#16a34a"
                btn_start.hovercolor = "#22c55e"
            else:
                btn_start.color = "#475569"
                btn_start.hovercolor = "#475569"

            if self.state in ("CALIBRATING", "PLAYING"):
                self.scroll_time += dt

            t_start = self.scroll_time
            t_end = t_start + self.view_span_sec
            ax_track.set_xlim(t_start, t_end)

            stars_scatter.set_offsets(np.column_stack([t_start + star_offsets_x, star_y]))
            moon_patch.center = (t_end - 1.15, 1.10)

            t_abs_grid = t_start + t_grid
            bg_hill = 0.42 + 0.14 * np.sin(0.55 * t_abs_grid + 0.8) + 0.06 * np.cos(1.1 * t_abs_grid)
            bg_poly.set_xy(np.column_stack([
                np.concatenate([[t_start], t_abs_grid, [t_end]]),
                np.concatenate([[-0.22], bg_hill, [-0.22]])
            ]))

            fg_hill = np.array([self.terrain_height_at_time(float(tv)) for tv in t_abs_grid], dtype=float)
            fg_poly.set_xy(np.column_stack([
                np.concatenate([[t_start], t_abs_grid, [t_end]]),
                np.concatenate([[-0.22], fg_hill, [-0.22]])
            ]))
            hill_crest_line.set_data(t_abs_grid, fg_hill)

            base_k = math.floor(t_start / prop_step)
            for idx in range(n_props):
                k = base_k + idx
                tk = k * prop_step
                hk = self.terrain_height_at_time(tk)
                if idx % 2 == 0:
                    shrub_patches[idx].set_visible(True)
                    shrub_patches[idx].center = (tk, hk + 0.035)
                    flower_stems[idx].set_data([], [])
                    flower_heads[idx].set_visible(False)
                else:
                    shrub_patches[idx].set_visible(False)
                    flower_stems[idx].set_data([tk, tk], [hk, hk + 0.055])
                    flower_heads[idx].set_visible(True)
                    flower_heads[idx].center = (tk, hk + 0.068)

            plane_t = t_start + self.pacer_offset
            bike_t = t_start + self.bike_offset
            p_elev = self.terrain_height_at_time(plane_t)
            plane_y = p_elev + 0.15

            if self.state in ("CALIBRATING", "PLAYING"):
                self.plane_trail_t.append(plane_t)
                self.plane_trail_y.append(plane_y)
            plane_trail_line.set_data(list(self.plane_trail_t), list(self.plane_trail_y))

            plane_body.center = (plane_t, plane_y)
            plane_tail.set_xy([
                [plane_t - 0.24, plane_y + 0.01],
                [plane_t - 0.34, plane_y + 0.11],
                [plane_t - 0.13, plane_y + 0.02],
            ])
            plane_wing.set_xy([
                [plane_t - 0.09, plane_y],
                [plane_t + 0.04, plane_y + 0.095],
                [plane_t + 0.12, plane_y],
            ])
            plane_win.center = (plane_t + 0.14, plane_y + 0.012)

            wy = self.user_elev + r_wheel
            w_left_x = bike_t - 0.14
            w_right_x = bike_t + 0.14
            bike_w_left.center = (w_left_x, wy)
            bike_w_right.center = (w_right_x, wy)

            seat_x, seat_y = bike_t - 0.04, wy + 0.065
            bb_x, bb_y = bike_t - 0.01, wy + 0.005
            handle_x, handle_y = bike_t + 0.09, wy + 0.072

            bike_frame.set_data(
                [w_left_x, bb_x, w_right_x, bb_x, seat_x, bb_x, handle_x],
                [wy, bb_y, wy, bb_y, seat_y, bb_y, handle_y]
            )
            bike_rider.set_data(
                [bb_x, seat_x - 0.02, handle_x - 0.01],
                [bb_y + 0.01, seat_y + 0.075, handle_y + 0.015]
            )
            bike_head.center = (seat_x + 0.01, seat_y + 0.105)

            recent_pkts = [t for t in list(self.pkt_times) if (now_m - t) <= 2.0]
            pkt_hz = len(recent_pkts) / 2.0 if recent_pkts else 0.0
            is_live = self.has_pkt and ((now_m - self.last_pkt_t) < 1.5)
            link_str = f"LIVE ({pkt_hz:.0f}Hz)" if is_live else "NO PACKETS"
            inh_flag = "YES" if self.confirmed_label == "INHALE" else "NO"

            mode_note = ""
            rem_str = "--"

            if self.state == "IDLE_PRECAL":
                top_banner.set_text(
                    f"STEP 1: RUN 3-TRIAL CALIBRATION  |  GAME TIME: {self.session_minutes:.1f} MIN"
                )
                mode_note = (
                    "Stage: Pre-Calibration\n"
                    "Click '3-TRIAL CALIB' to learn\n"
                    "your inhale & exhale first."
                )

            elif self.state == "CALIBRATING":
                elapsed_t = max(0.0, now_m - self.cal_trial_start)
                if elapsed_t < self.cal_inh_dur:
                    prompt = f"INHALE ({self.cal_inh_dur - elapsed_t:.1f}s)"
                else:
                    prompt = f"EXHALE ({max(0.0, self.cal_trial_len - elapsed_t):.1f}s)"
                top_banner.set_text(
                    f"CALIBRATING TRIAL {self.cal_trial_idx + 1}/{self.total_cal_trials}: {prompt}"
                )
                mode_note = (
                    f"Stage: Calibrating ({self.cal_trial_idx + 1}/3)\n"
                    f"Prompt: {prompt}\n"
                    "Breathe slowly & smoothly."
                )

            elif self.state == "READY_TO_PLAY":
                top_banner.set_text(
                    f"3-TRIAL CALIBRATION COMPLETE  |  CLICK 'START GAME' ({self.session_minutes:.1f} MIN)"
                )
                mode_note = (
                    "Stage: Calibration Done!\n"
                    "Click 'START GAME' to ride\n"
                    "with the airplane pacer."
                )

            elif self.state == "PLAYING":
                play_elapsed = max(0.0, now_m - self.play_start_time)
                rem_session = max(0.0, self.play_duration_sec - play_elapsed)
                rem_str = f"{rem_session:.0f}s"
                if rem_session <= 0.0:
                    self.state = "FINISHED"

                c_idx = int(play_elapsed // self.cycle_len)
                if c_idx > self.last_cycle_idx:
                    self.cycles_done += (c_idx - self.last_cycle_idx)
                    self.last_cycle_idx = c_idx

                step_name, expected_cls, rem_step = self.phase_info_at_time(plane_t)
                pos_err = abs(self.user_elev - p_elev)
                cls_bonus = 0.25 if self.confirmed_label == expected_cls else 0.0
                step_score = float(np.clip((1.0 - pos_err) * 0.75 + cls_bonus, 0.0, 1.0))

                self.harmony_hist.append(step_score)
                harm_arr = np.array(list(self.harmony_hist), dtype=float)
                self.harmony_pct = float(np.mean(harm_arr)) * 100.0 if len(harm_arr) > 0 else 0.0

                if step_score >= 0.60:
                    self.streak += 1
                    self.best_streak = max(self.best_streak, self.streak)
                    self.score += step_score * (1.0 + min(self.streak / 50.0, 1.0)) * 0.45
                else:
                    self.streak = 0
                    self.score += step_score * 0.15

                top_banner.set_text(
                    f"{step_name} ({rem_step:.1f}s)  |  SCORE: {int(self.score)}  |  LEFT: {rem_str}"
                )
                mode_note = (
                    f"Stage: Playing ({rem_str})\n"
                    f"Target: {expected_cls}\n"
                    f"Cycles: {self.cycles_done} | Score: {int(self.score)}"
                )

            else:  # FINISHED
                top_banner.set_text(
                    f"SESSION FINISHED  |  SCORE: {int(self.score)}  |  HARMONY: {self.harmony_pct:.0f}%"
                )
                mode_note = (
                    f"Stage: Finished\n"
                    f"Final Score: {int(self.score)}\n"
                    f"Click START GAME to replay."
                )

            side_txt.set_text(
                f"LINK       : {link_str}\n"
                f"PACKETS    : {self.packet_total}\n"
                f"STATE      : {self.confirmed_label}\n"
                f"INHALING   : {inh_flag}\n"
                f"RAW IMU    : {self.latest_raw:+.4f}\n"
                f"FILTERED   : {self.latest_filt:+.4f}\n"
                f"CAL Z-SIG  : {self.latest_cal:+.2f}\n"
                f"VELOCITY   : {self.latest_vel:+.4f}\n"
                f"BIKE ELEV  : {self.user_elev:.2f}\n"
                f"HARMONY    : {self.harmony_pct:3.0f}%\n"
                f"SCORE      : {int(self.score)} pts\n"
                f"DURATION   : {self.session_minutes:.1f}m\n"
                f"------------------------------\n"
                f"{mode_note}"
            )

            hud_bars[0].set_width(float(np.clip(self.harmony_pct / 100.0, 0.0, 1.0)))
            hud_bars[1].set_width(float(np.clip(self.streak / 100.0, 0.0, 1.0)))

            return [hud_bars[0], hud_bars[1], quote_txt, side_txt, top_banner]

        _anim = FuncAnimation(fig, update, interval=16, blit=False, cache_frame_data=False)
        try:
            plt.show()
        finally:
            self.stop_event.set()
            self.sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fluent Evening Moon Hills Box Breathing Game")
    parser.add_argument("--port", type=int, default=5005, help="UDP port receiving ESP32 packets")
    args = parser.parse_args()

    game = FluentLunarBreathGame(port=args.port)
    game.run()


if __name__ == "__main__":
    main()