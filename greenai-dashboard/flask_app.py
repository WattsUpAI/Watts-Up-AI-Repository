import time
import threading
import csv
import io
import webbrowser
from collections import deque
from flask import Flask, jsonify, render_template, send_file, request
import pynvml

# Initialize NVML
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

app = Flask(__name__)

# Keep up to 3600 points (~1 hour at 1 Hz)
MAX_LEN = 3600
t_vals, p_vals, e_vals, temp_vals = (deque(maxlen=MAX_LEN) for _ in range(4))

# Default electricity rate (₱ per kWh)
RATE_PHP_PER_KWH = 13.0127

start_time = time.time()
cum_energy = 0.0
last_t, last_p = 0.0, 0.0

def logger_thread():
    global cum_energy, last_t, last_p
    while True:
        now = time.time() - start_time
        power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        p = power_mw / 1000.0  # convert mW to W
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)

        # integrate energy (J) via trapezoid rule
        dt = now - last_t
        cum_energy += (last_p + p) / 2 * dt

        # store values
        t_vals.append(now)
        p_vals.append(p)
        e_vals.append(cum_energy)
        temp_vals.append(temp)

        last_t, last_p = now, p
        time.sleep(1)

@app.route("/metrics")
def metrics():
    if not t_vals:
        return jsonify({})
    # Convert energy to kWh and compute cost
    energy_kwh = [e / 3_600_000 for e in e_vals]  # J → kWh
    costs      = [kwh * RATE_PHP_PER_KWH for kwh in energy_kwh]

    return jsonify({
        "time": list(t_vals),
        "power": list(p_vals),
        "energy": list(e_vals),
        "temp": list(temp_vals),
        "cost": costs,
        "current": {
            "power": p_vals[-1],
            "energy": e_vals[-1],
            "temp": temp_vals[-1],
            "cost": costs[-1]
        },
        "stats": {
            "power_min": min(p_vals), "power_max": max(p_vals),
            "energy_min": min(e_vals), "energy_max": max(e_vals),
            "temp_min": min(temp_vals), "temp_max": max(temp_vals),
            "cost_min": min(costs),   "cost_max": max(costs)
        }
    })

@app.route("/set_rate", methods=["POST"])
def set_rate():
    global RATE_PHP_PER_KWH
    data = request.get_json()
    RATE_PHP_PER_KWH = float(data.get("rate", RATE_PHP_PER_KWH))
    return ("", 204)

@app.route("/reset", methods=["POST"])
def reset():
    global start_time, cum_energy, last_t, last_p
    for dq in (t_vals, p_vals, e_vals, temp_vals):
        dq.clear()
    start_time = time.time()
    cum_energy = 0.0
    last_t = last_p = 0.0
    return ("", 204)

@app.route("/export")
def export():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["time_s","power_W","energy_J","temp_C","cost_php"])
    for t, p, e, temp in zip(t_vals, p_vals, e_vals, temp_vals):
        cost = (e / 3_600_000) * RATE_PHP_PER_KWH
        writer.writerow([t, p, e, temp, cost])
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="gpu_metrics.csv"
    )

@app.route("/")
def index():
    return render_template("index.html", rate=RATE_PHP_PER_KWH)

if __name__ == "__main__":
    # Start logging thread
    threading.Thread(target=logger_thread, daemon=True).start()
    # Open browser automatically
    webbrowser.open("http://localhost:5000")
    # Run the Flask server
    app.run(host="0.0.0.0", port=5000)
    print("🚀  Dashboard running at http://localhost:5000")

