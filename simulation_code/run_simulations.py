import os
# import simulation
import simulation_100_fixedbeta_fixedhazards_sumtoone as simulation

models = [
    "flat_NoDecay",
    "flat_Decay",
    "hybrid_FreeWeights_NoDecay",
    "hybrid_FreeWeights_Decay",
    "hybrid_Pearce_Hall_NoDecay",
    "hybrid_Pearce_Hall_Decay",
    "full_Bayesian"
]

array_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
array_count = int(os.environ["SLURM_ARRAY_TASK_COUNT"])

# list of all model x parameter-set combinations
jobs = []

for model_type in models:
    n_parameter_sets = len(simulation.sample_parameter_sets(model_type, seed = 1))

    for parameter_set in range(1, n_parameter_sets + 1):
        jobs.append((model_type, parameter_set))

# give this array task only its own subset
assigned_jobs = jobs[array_id::array_count]

for model_type in models:

    parameter_set_ids = [
        parameter_set
        for job_model, parameter_set in assigned_jobs
        if job_model == model_type
    ]

    if parameter_set_ids:
        simulation.run_model_simulation(
            model_type = model_type,
            seed = 1,
            parameter_set_ids = parameter_set_ids
        )
