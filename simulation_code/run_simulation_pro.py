import os
from multiprocessing import get_context
import simulation_pro


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    n_workers = 4
    seed = 1
    output_dir = "simulation_results_pro_150"

    jobs = [(model_type, seed, output_dir) for model_type in simulation_pro.model_configs]

    with get_context("spawn").Pool(processes = n_workers) as pool:
        pool.starmap(simulation_pro.run_model_simulation, jobs, chunksize = 1)