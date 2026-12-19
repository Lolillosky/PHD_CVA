from math import sqrt
from statistics import NormalDist

import matplotlib.pyplot as plt
import torch
import numpy as np



def validate_closed_form_formula(portfolio, cf_handler, simulator, num_sims,seed, conf_level):


    option_price_array = np.zeros(len(cf_handler.ccr_indexes))
    average_disc_cf_array = np.zeros(len(cf_handler.ccr_indexes))
    average_disc_std_array = np.zeros(len(cf_handler.ccr_indexes))

    for i, sim_index in enumerate(cf_handler.ccr_indexes):

        torch.manual_seed(seed)

        risk_factor_paths = simulator.simulate_same_path_up_do_date(num_sims, cf_handler.simulation_dates , pivot_step_idx= sim_index)

        sum_discounted_cf_ccr, _, _, _, _ = \
                    cf_handler.compute_cashflows(asset_prices=risk_factor_paths)

        closed_form = portfolio.calc_NPV_paths(risk_factor_paths)

        average_disc_cf_array[i] = sum_discounted_cf_ccr[:, i].mean().item()
        average_disc_std_array[i] = sum_discounted_cf_ccr[:, i].std().item()
        option_price_array[i] = closed_form[:, i].mean().item()

        z = NormalDist().inv_cdf((1 + conf_level) / 2)
        margin = z * average_disc_std_array / np.sqrt(num_sims)
        ccr_dates = cf_handler.ccr_dates.detach().cpu().numpy()

    plt.plot(ccr_dates, option_price_array, "o-", color="blue", label="Closed form")
    plt.plot(ccr_dates, average_disc_cf_array, "o-", color="orange", label="MC average")
    plt.fill_between(
        ccr_dates,
        average_disc_cf_array - margin,
        average_disc_cf_array + margin,
        color="orange",
        alpha=0.25,
        label=f"{conf_level:.0%} pointwise MC CI",
    )
    plt.legend()
    plt.show()
        
