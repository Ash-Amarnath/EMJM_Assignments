import math
import socket
import time
import network
from machine import Pin, SoftI2C

# ---------------- WIFI & LAPTOP TARGET ----------------
WIFI_SSID = "ESP32-workshop"
WIFI_PASSWORD = "GondaWorkshops2026"
PC_IP = "192.168.178.52"
PC_UDP_PORT = 5005

# ---------------- PINS & SAMPLING ----------------
PIN_SDA = 21
PIN_SCL = 18
PIN_LED_GREEN = 4   # Inhale -> GPIO 4 (Green)
PIN_LED_RED = 5     # Exhale -> GPIO 5 (Red)

SAMPLE_HZ = 50
SAMPLE_PERIOD_MS = 1000 // SAMPLE_HZ
PRINT_EVERY_N = 10

MIN_PHASE_MS = 850
TRANSITION_GUARD_MS = 350

led_green = Pin(PIN_LED_GREEN, Pin.OUT)
led_red = Pin(PIN_LED_RED, Pin.OUT)
led_green.value(0)
led_red.value(0)

i2c = SoftI2C(sda=Pin(PIN_SDA), scl=Pin(PIN_SCL), freq=400000)


def set_local_leds(phase_code):
    #  1 = INHALE -> Green LED (GPIO 4)
    # -1 = EXHALE -> Red LED (GPIO 5)
    #  0 = IDLE   -> Both OFF
    if phase_code == 1:
        led_green.value(1)
        led_red.value(0)
    elif phase_code == -1:
        led_green.value(0)
        led_red.value(1)
    else:
        led_green.value(0)
        led_red.value(0)


def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
        print("Connecting to Wi-Fi:", WIFI_SSID)
        wlan.connect(WIFI_SSID, WIFI_PASSWORD)
        for _ in range(40):
            if wlan.isconnected():
                break
            time.sleep(0.25)
    if wlan.isconnected():
        print("Wi-Fi connected! ESP32 IP:", wlan.ifconfig()[0])
        return True
    print("Wi-Fi connection failed.")
    return False


class BreathIMUProcessor:
    def __init__(self, i2c_bus):
        self.i2c = i2c_bus
        self.addr = None

        self.smooth_fast = 0.0
        self.baseline_slow = 0.0
        self.prev_detrend = 0.0
        self.smooth_vel = 0.0
        self.has_init = False

        self.confirmed_led = 0
        self.candidate_led = 0
        self.candidate_since_ms = time.ticks_ms()
        self.last_led_change_ms = time.ticks_ms()

        self.init_sensor()

    def init_sensor(self):
        devices = self.i2c.scan()
        print("I2C scan found:", [hex(d) for d in devices])
        for candidate in (0x68, 0x69):
            if candidate in devices:
                self.addr = candidate
                break
        if self.addr is not None:
            self.i2c.writeto_mem(self.addr, 0x6B, b"\x00")
            time.sleep_ms(50)
            print("MPU6050 ready at:", hex(self.addr))
        else:
            print("MPU6050 not found on I2C; using fallback test signal.")

    @staticmethod
    def _to_i16(high_b, low_b):
        val = (high_b << 8) | low_b
        return val - 65536 if val >= 32768 else val

    def _read_raw_imu(self, t_sec):
        if self.addr is None:
            raw_sig = 0.5 * math.sin(2.0 * math.pi * 0.20 * t_sec)
            return raw_sig, (0.0, 0.0, 0.0)

        data = self.i2c.readfrom_mem(self.addr, 0x3B, 14)
        ax = self._to_i16(data[0], data[1]) / 16384.0
        ay = self._to_i16(data[2], data[3]) / 16384.0
        az = self._to_i16(data[4], data[5]) / 16384.0
        gx = self._to_i16(data[8], data[9]) / 131.0
        gy = self._to_i16(data[10], data[11]) / 131.0
        gz = self._to_i16(data[12], data[13]) / 131.0

        pitch = math.atan2(ax, math.sqrt(ay * ay + az * az))
        gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz) * 0.0015
        # Flipped sign so inhale -> + and exhale -> -
        raw_sig = -(pitch + 0.10 * gyro_mag)
        return raw_sig, (ax, ay, az)

    def step(self, t_sec, now_ms):
        raw_sig, accel = self._read_raw_imu(t_sec)

        if not self.has_init:
            self.smooth_fast = raw_sig
            self.baseline_slow = raw_sig
            self.prev_detrend = 0.0
            self.smooth_vel = 0.0
            self.has_init = True

        self.smooth_fast = 0.86 * self.smooth_fast + 0.14 * raw_sig
        self.baseline_slow = 0.994 * self.baseline_slow + 0.006 * raw_sig
        detrended = self.smooth_fast - self.baseline_slow

        inst_vel = (detrended - self.prev_detrend) * SAMPLE_HZ
        self.prev_detrend = detrended
        self.smooth_vel = 0.82 * self.smooth_vel + 0.18 * inst_vel

        # Positive detrended = INHALE (Green GPIO 4), Negative detrended = EXHALE (Red GPIO 5)
        if detrended > 0.010 and self.smooth_vel >= -0.002:
            raw_code = 1
        elif detrended < -0.010 and self.smooth_vel <= 0.002:
            raw_code = -1
        else:
            raw_code = 0

        if raw_code != self.candidate_led:
            self.candidate_led = raw_code
            self.candidate_since_ms = now_ms

        held_ms = time.ticks_diff(now_ms, self.candidate_since_ms)
        since_change_ms = time.ticks_diff(now_ms, self.last_led_change_ms)

        if (
            self.candidate_led != self.confirmed_led
            and held_ms >= MIN_PHASE_MS
            and since_change_ms >= TRANSITION_GUARD_MS
        ):
            self.confirmed_led = self.candidate_led
            self.last_led_change_ms = now_ms

        set_local_leds(self.confirmed_led)
        return raw_sig, detrended, accel


def main():
    connect_wifi()
    imu = BreathIMUProcessor(i2c)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    seq = 0
    t_origin = time.ticks_ms()
    print("Starting smoothed biological breath streaming (inhale=PIN4_GREEN, exhale=PIN5_RED)...")

    while True:
        loop_start = time.ticks_ms()
        t_sec = time.ticks_diff(loop_start, t_origin) / 1000.0

        raw_sig, detrended, (ax, ay, az) = imu.step(t_sec, loop_start)
        ts_ms = time.ticks_diff(loop_start, t_origin)

        packet = f"{seq},{ts_ms},{detrended:.6f}\n".encode("utf-8")

        sent_ok = True
        try:
            sock.sendto(packet, (PC_IP, PC_UDP_PORT))
        except OSError as e:
            sent_ok = False
            if seq % (PRINT_EVERY_N * 5) == 0:
                print("UDP send error:", e)

        if seq == 0 or (seq % PRINT_EVERY_N == 0):
            if imu.confirmed_led == 1:
                led_name = "INHALE(PIN4_GREEN)"
            elif imu.confirmed_led == -1:
                led_name = "EXHALE(PIN5_RED)"
            else:
                led_name = "IDLE(OFF)"

            print(
                f"[seq={seq} t={t_sec:.1f}s] raw={raw_sig:+.5f} filt={detrended:+.5f} "
                f"accel=({ax:+.2f},{ay:+.2f},{az:+.2f}) led={led_name} udp={'OK' if sent_ok else 'ERR'}"
            )

        seq += 1
        spent = time.ticks_diff(time.ticks_ms(), loop_start)
        rem = SAMPLE_PERIOD_MS - spent
        if rem > 0:
            time.sleep_ms(rem)


if __name__ == "__main__":
    main()