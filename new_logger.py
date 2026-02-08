import time
import threading
import runpy
import pynvml
import numpy as np

class GPULogger:
    def __init__(self, gpu_index=0, interval=1.0):
        """
        Initializes the GPU logger.
        :param gpu_index: Index of the GPU to monitor.
        :param interval: Time interval (in seconds) between log entries.
        """
        self.gpu_index = gpu_index
        self.interval = interval
        self.log_data = []
        self.running = False
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

    def start(self):
        """Starts logging GPU power and temperature in a background thread."""
        self.running = True
        self.thread = threading.Thread(target=self._log)
        self.thread.start()

    def _log(self):
        while self.running:
            timestamp = time.time()
            power_mW = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            temp_C = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            self.log_data.append((timestamp, power_mW / 1000.0, temp_C))
            time.sleep(self.interval)

    def stop(self):
        """Stops logging and shuts down NVML."""
        self.running = False
        self.thread.join()
        pynvml.nvmlShutdown()

    def compute_metrics(self):
        """
        Computes metrics from the log data:
            - Duration (seconds)
            - Average power draw (Watts)
            - Standard deviation of power (Watts)
            - Total energy consumption (Joules) via trapezoidal integration
            - Average, minimum, and maximum temperature (°C)
        Returns:
            Dictionary with the computed metrics.
        """
        if not self.log_data:
            return None
        
        timestamps, powers, temps = zip(*self.log_data)
        timestamps = np.array(timestamps)
        powers = np.array(powers)
        temps = np.array(temps)
        
        duration = timestamps[-1] - timestamps[0]
        avg_power = np.mean(powers)
        std_power = np.std(powers, ddof=1)
        total_energy = np.trapz(powers, timestamps)
        avg_temp = np.mean(temps)
        min_temp = np.min(temps)
        max_temp = np.max(temps)
        
        return {
            "duration": duration,
            "avg_power": avg_power,
            "std_power": std_power,
            "total_energy": total_energy,
            "avg_temp": avg_temp,
            "min_temp": min_temp,
            "max_temp": max_temp
        }

if __name__ == "__main__":
    run_file = "train_vit.py"
    num_runs = 5
    all_metrics = []

    for run_num in range(1, num_runs + 1):
        print(f"Run #{run_num}")
        logger = GPULogger(gpu_index=0, interval=1.0)
        logger.start()
        
        runpy.run_path(run_file, run_name="__main__")
        
        logger.stop()
        metrics = logger.compute_metrics()
        all_metrics.append(metrics)

        print(f"  Duration:       {metrics['duration']:.2f} s")
        print(f"  Avg Power:      {metrics['avg_power']:.2f} W")
        print(f"  Std Power:      {metrics['std_power']:.2f} W")
        print(f"  Total Energy:   {metrics['total_energy']:.2f} J")
        print(f"  Avg Temp:       {metrics['avg_temp']:.2f} °C")
        print(f"  Min Temp:       {metrics['min_temp']:.2f} °C")
        print(f"  Max Temp:       {metrics['max_temp']:.2f} °C")
        print()

    # Aggregate across runs
    durations = np.array([m['duration'] for m in all_metrics])
    avg_powers = np.array([m['avg_power'] for m in all_metrics])
    std_powers = np.array([m['std_power'] for m in all_metrics])
    energies = np.array([m['total_energy'] for m in all_metrics])
    avg_temps = np.array([m['avg_temp'] for m in all_metrics])

    print("=== Summary Across Runs ===")
    print(f"Duration:   {durations.mean():.2f} ± {durations.std(ddof=1):.2f} s")
    print(f"Avg Power:  {avg_powers.mean():.2f} ± {avg_powers.std(ddof=1):.2f} W")
    print(f"Total Energy: {energies.mean():.2f} ± {energies.std(ddof=1):.2f} J")
    print(f"Avg Temp:   {avg_temps.mean():.2f} ± {avg_temps.std(ddof=1):.2f} °C")

# 2295 MHz @ 875
# 2295 MHz @ 825
# 2295 MHz @ 775