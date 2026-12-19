from turtle import pen

import torch
from torch_config import resolve_device_dtype, standard_normal_cdf


def black(Forward: torch.FloatTensor, Strike: torch.FloatTensor, 
          TTM: torch.FloatTensor, rate: torch.FloatTensor, Vol: torch.FloatTensor,
          IsCall: bool,  device=None, dtype=None,) -> torch.FloatTensor  :

  '''
  Inputs:
  -------
    Forward (float): Forward value
    Strike (float): strike price
    TTM (float): time to maturity in years
    rate (float): risk free rate
    Vol (float): volatility
    IsCall (bool): True if call option, False if put option
  Outputs:
  --------
    Option premium (float)
  '''

  return black_vectorized(Forward, Strike, TTM, rate, Vol, IsCall, device=device, dtype=dtype)


def black_vectorized(Forward: torch.FloatTensor, Strike: torch.FloatTensor,
                     TTM: torch.FloatTensor, rate: torch.FloatTensor, Vol: torch.FloatTensor,
                     IsCall: bool, device=None, dtype=None,
                     eps: float = 1e-12) -> torch.FloatTensor:

  '''
  Vectorized Black option pricing.

  Inputs can be scalars or tensors with broadcast-compatible shapes.
  This function supports mixed batches where some maturities are zero.
  '''

  device, dtype = resolve_device_dtype(device, dtype)

  # Promote inputs to tensors for broadcasted elementwise operations.
  Forward = torch.as_tensor(Forward, device=device, dtype=dtype)
  Strike = torch.as_tensor(Strike, device=device, dtype=dtype)
  TTM = torch.as_tensor(TTM, device=device, dtype=dtype)
  rate = torch.as_tensor(rate, device=device, dtype=dtype)
  Vol = torch.as_tensor(Vol, device=device, dtype=dtype)

  if torch.any(Forward <= 0):
    raise ValueError('Negative forward in BS formula.')
  if torch.any(TTM < 0):
    raise ValueError('Negative time to maturity in BS formula.')
  if torch.any(Vol < 0):
    raise ValueError('Negative volatility in BS formula.')
  if torch.any(Strike <= 0):
    raise ValueError('Negative strike in BS formula.')

  positive_ttm = TTM > 0
  positive_vol = Vol > 0
  use_black = positive_ttm & positive_vol

  # Guard divisions/logs when TTM or Vol are zero; values are replaced for these entries later.
  safe_ttm = torch.clamp(TTM, min=eps)
  safe_vol = torch.clamp(Vol, min=eps)
  sqrt_ttm = torch.sqrt(safe_ttm)

  log_fk = torch.log(Forward / Strike)
  d1 = (log_fk + 0.5 * safe_vol * safe_vol * safe_ttm) / (safe_vol * sqrt_ttm)
  d2 = d1 - safe_vol * sqrt_ttm

  discount = torch.exp(-rate * safe_ttm)
  call_price = (Forward * standard_normal_cdf(d1) - Strike * standard_normal_cdf(d2)) * discount
  put_price = (-Forward * standard_normal_cdf(-d1) + Strike * standard_normal_cdf(-d2)) * discount
  model_price = call_price if IsCall else put_price

  intrinsic = torch.maximum(Forward - Strike, torch.zeros_like(Forward)) if IsCall \
      else torch.maximum(Strike - Forward, torch.zeros_like(Forward))

  return torch.where(use_black, model_price, intrinsic)
    


def basket_geom_asian(init_time_array, value_date_index, risk_free_rate, num_assets,
                     assets_vol, assets_correl, price_history, IsCall,
                     device=None, dtype=None):
  '''
  Inputs:
  -------
  * init_time_array (array(float)): array of initial times for the asian dates.
  * value_date_index (int): index, within the array of asian dates indicating the value date.
  * risk_free_rate (float): risk free rate
  * num_assets (int): number of underlying assets.
  * assets_vol (array(float)): array of indiv assets vols.
  * assets_correl (array(float, float)): matrix of correlations
  * price_history (array(float, float)): history of fixings of the underlyings up to value date. Assets per row, time steps per column.
  * IsCall (bool): True if call option, False if put option
  Outputs:
  --------
  * Option price (float)
  '''

  device, dtype = resolve_device_dtype(device, dtype)
  init_time_array = torch.as_tensor(init_time_array, device=device, dtype=dtype)
  assets_vol = torch.as_tensor(assets_vol, device=device, dtype=dtype)
  assets_correl = torch.as_tensor(assets_correl, device=device, dtype=dtype)
  risk_free_rate = torch.as_tensor(risk_free_rate, device=device, dtype=dtype)
  price_history = torch.as_tensor(price_history, device=device, dtype=dtype)


  num_asian_dates = len(init_time_array)
  pending_times_array = init_time_array[value_date_index+1:] - init_time_array[value_date_index]

  mu = torch.sum(risk_free_rate - 0.5*assets_vol*assets_vol)*torch.sum(pending_times_array) / (num_assets * (num_asian_dates-1))

  diag_vol = torch.diag(assets_vol.reshape(-1))
  cov_matrix = torch.matmul(diag_vol, torch.matmul(assets_correl, diag_vol))

  xx, yy = torch.meshgrid(pending_times_array, pending_times_array, indexing='ij')
  z = torch.minimum(xx, yy)

  V = torch.sum(cov_matrix) * torch.sum(z) / (num_assets*num_assets*(num_asian_dates-1)*(num_asian_dates-1))

  Forward = torch.pow(torch.prod(price_history[:, 1:value_date_index+1] / price_history[:,0].reshape(-1,1)),1.0/(num_assets * (num_asian_dates-1)))

  Forward *= torch.pow(torch.prod(price_history[:,value_date_index] / price_history[:,0]), (num_asian_dates-value_date_index-1)/(num_assets * (num_asian_dates-1)))

  Forward *= torch.exp(mu + 0.5 * V)

  remaining_maturity = init_time_array[-1] - init_time_array[value_date_index]
  safe_remaining_maturity = torch.clamp(remaining_maturity, min=1e-12)


  return black(Forward, 1.0, remaining_maturity, risk_free_rate, torch.sqrt(V / safe_remaining_maturity), IsCall, device=device, dtype=dtype)


def basket_geom_asian_vectorized(init_time_array, risk_free_rate, num_assets,
                                 assets_vol, assets_correl, price_history, IsCall,
                                 device=None, dtype=None,
                                 keep_feature_dim=True):
  '''
  Inputs:
  -------
  * init_time_array (array(float)): array of initial times for the asian dates.
  * risk_free_rate (float): risk free rate
  * num_assets (int): number of underlying assets.
  * assets_vol (array(float)): array of indiv assets vols.
  * assets_correl (array(float, float)): matrix of correlations
  * price_history (array): fixing history with RNN-style shape
    (simulations, time, assets).
  * IsCall (bool): True if call option, False if put option
  * keep_feature_dim (bool): when True, return (simulations, time, 1). When
    False, return (simulations, time).
  Outputs:
  --------
  * Option values with RNN-style shape (simulations, time, 1), or
    (simulations, time) when keep_feature_dim is False.
  '''

  device, dtype = resolve_device_dtype(device, dtype)

  init_time_array = torch.as_tensor(init_time_array, device=device, dtype=dtype)
  assets_vol = torch.as_tensor(assets_vol, device=device, dtype=dtype)
  assets_correl = torch.as_tensor(assets_correl, device=device, dtype=dtype)
  risk_free_rate = torch.as_tensor(risk_free_rate, device=device, dtype=dtype)
  price_history = torch.as_tensor(price_history, device=device, dtype=dtype)

  num_asian_dates = init_time_array.numel()

  if price_history.ndim != 3:
    raise ValueError('price_history must have shape (simulations, time, assets)')

  if price_history.shape[2] != num_assets:
    raise ValueError('num_assets does not match price_history.shape[2]')

  if price_history.shape[1] != num_asian_dates:
    raise ValueError('price_history time dimension must match len(init_time_array)')

  if num_asian_dates < 2:
    raise ValueError('init_time_array must contain at least two dates')

  # Precompute deterministic terms for each valuation date.
  mu = torch.zeros(num_asian_dates, device=price_history.device, dtype=price_history.dtype)
  V = torch.zeros_like(mu)

  drift_sum = torch.sum(risk_free_rate - 0.5 * assets_vol * assets_vol)

  diag_vol = torch.diag(assets_vol.reshape(-1))
  cov_matrix = torch.matmul(diag_vol, torch.matmul(assets_correl, diag_vol))

  for value_date_index in range(num_asian_dates):
    pending_times_array = init_time_array[value_date_index+1:] - init_time_array[value_date_index]
    if pending_times_array.numel() == 0:
      continue

    mu[value_date_index] = drift_sum * torch.sum(pending_times_array) / (num_assets * (num_asian_dates - 1))

    xx, yy = torch.meshgrid(pending_times_array, pending_times_array, indexing='ij')
    z = torch.minimum(xx, yy)
    V[value_date_index] = torch.sum(cov_matrix) * torch.sum(z) / (
        num_assets * num_assets * (num_asian_dates - 1) * (num_asian_dates - 1)
    )

  rel_prices = price_history / price_history[:, 0:1, :]

  # Product over historical fixings up to each valuation date.
  hist_factor = torch.ones((price_history.shape[0], num_asian_dates), device=price_history.device, dtype=price_history.dtype)
  cum_hist = torch.cumprod(rel_prices[:, 1:, :], dim=1)
  hist_factor[:, 1:] = torch.pow(
      torch.prod(cum_hist, dim=2),
      1.0 / (num_assets * (num_asian_dates - 1)),
  )

  # Factor from known current fixing at each valuation date.
  per_date_asset_prod = torch.prod(rel_prices, dim=2)
  remaining_fixings = (num_asian_dates - 1) - torch.arange(num_asian_dates, device=price_history.device, dtype=price_history.dtype)
  current_exponent = remaining_fixings / (num_assets * (num_asian_dates - 1))
  current_factor = torch.pow(per_date_asset_prod, current_exponent.unsqueeze(0))

  forward = hist_factor * current_factor * torch.exp((mu + 0.5 * V).unsqueeze(0))

  remaining_maturity = init_time_array[-1] - init_time_array
  vol_per_date = torch.sqrt(V / torch.clamp(remaining_maturity, min=1e-12))

  option_values = black_vectorized(
      forward,
      1.0,
      remaining_maturity.unsqueeze(0),
      risk_free_rate,
      vol_per_date.unsqueeze(0),
      IsCall,
      device=price_history.device,
      dtype=price_history.dtype,
  )

  if keep_feature_dim:
    return option_values.unsqueeze(-1)

  return option_values



def basket_geom_asian_vectorized_generalized(risk_free_rate, num_assets,
                                 assets_vol, assets_correl, price_history, IsCall,
                                 ccr_dates, ccr_indexes, product_dates, product_indexes,
                                 current_geom_average=None, first_fixing=None,
                                 device=None, dtype=None,
                                 keep_feature_dim=True, strike=1.0):
  '''
  Inputs:
  -------
  * ccr_dates (array(float)): array of ccr dates.
  * product_dates (array(float)): full contractual schedule, including the reference fixing.
  * product_indexes: simulation indexes for the full schedule or its nonnegative dates.
  * risk_free_rate (float): risk free rate
  * num_assets (int): number of underlying assets.
  * assets_vol (array(float)): array of indiv assets vols.
  * assets_correl (array(float, float)): matrix of correlations
  * price_history (array): fixing history with RNN-style shape
    (simulations, time, assets).
  * IsCall (bool): True if call option, False if put option
  * strike (float): strike on the normalized geometric average (1.0 = 100%).
  * keep_feature_dim (bool): when True, return (simulations, time, 1). When
    False, return (simulations, time).
  Outputs:
  --------
  * Option values with RNN-style shape (simulations, time, 1), or
    (simulations, time) when keep_feature_dim is False.
  '''

  device, dtype = resolve_device_dtype(device, dtype)

  ccr_dates = torch.as_tensor(ccr_dates, device=device, dtype=dtype)
  product_dates = torch.as_tensor(product_dates, device=device, dtype=dtype)
  assets_vol = torch.as_tensor(assets_vol, device=device, dtype=dtype)
  assets_correl = torch.as_tensor(assets_correl, device=device, dtype=dtype)
  risk_free_rate = torch.as_tensor(risk_free_rate, device=device, dtype=dtype)
  price_history = torch.as_tensor(price_history, device=device, dtype=dtype)
  first_fixing = torch.as_tensor(first_fixing, device=device, dtype=dtype) if first_fixing is not None else None

  relevant_price_history_product_dates = price_history[:, product_indexes]
  relevant_price_history_ccr_dates = price_history[:, ccr_indexes]
  indexed_product_dates = product_dates
  if relevant_price_history_product_dates.shape[1] != product_dates.numel():
    indexed_product_dates = product_dates[product_dates >= 0]
    if relevant_price_history_product_dates.shape[1] != indexed_product_dates.numel():
      raise ValueError('product_indexes must align with all product dates or their nonnegative subset')

  num_asian_dates = product_dates.numel() -1

  if price_history.ndim != 3:
    raise ValueError('price_history must have shape (simulations, time, assets)')

  if price_history.shape[2] != num_assets:
    raise ValueError('num_assets does not match price_history.shape[2]')


  if num_asian_dates < 1:
    raise ValueError('product_dates must contain a reference date and at least one averaging date')

  # We assume that current_geom_average does not include t=0 fixing if there is a product date on that date. 
  if current_geom_average is not None:

    num_obs_sofar = len(product_dates[product_dates < ccr_dates[0]]) - 1

    if num_obs_sofar > 0:
      current_prod = current_geom_average ** (num_obs_sofar / num_asian_dates)
    else:
      current_prod = torch.tensor(1.0)

  else:
    current_prod = torch.tensor(1.0)



  # Initialize deterministic terms for each valuation date \mu and V.
  mu = torch.zeros(len(ccr_dates), device=price_history.device, dtype=price_history.dtype)
  V = torch.zeros_like(mu)

  drift_sum = torch.sum(risk_free_rate - 0.5 * assets_vol * assets_vol)


  diag_vol = torch.diag(assets_vol.reshape(-1))
  cov_matrix = torch.matmul(diag_vol, torch.matmul(assets_correl, diag_vol))

  # Compute relative prices wrt each assets fixing
  if product_dates[0] <= ccr_dates[0] and first_fixing is not None:
    rel_prices_product_dates = relevant_price_history_product_dates / first_fixing
    rel_prices_ccr_dates = relevant_price_history_ccr_dates / first_fixing
  else:
    rel_prices_product_dates = relevant_price_history_product_dates / relevant_price_history_product_dates[:, 0:1, :]
    rel_prices_ccr_dates = relevant_price_history_ccr_dates /  relevant_price_history_product_dates[:, 0:1, :]

  simulated_fixing_mask = (indexed_product_dates >= ccr_dates[0]) & (indexed_product_dates > product_dates[0])
  simulated_fixing_dates = indexed_product_dates[simulated_fixing_mask]
  future_cum_product_in_product_dates = torch.exp(
      torch.log(rel_prices_product_dates[:, simulated_fixing_mask, :]).sum(dim=2).cumsum(dim=1)
      / (num_assets * num_asian_dates)
  )

  rel_prices_ccr_dates[:,ccr_dates < product_dates[0],:] = 1

  product_in_ccr_dates = torch.prod(rel_prices_ccr_dates, dim=2) 


  # Compute deterministic terms for each valuation date \mu and V and cummulative products on each ccr observation date.

  future_cum_product_in_ccr_dates = torch.zeros(price_history.shape[0], ccr_dates.numel(), device=device, dtype=dtype)

  for value_date_index in range(ccr_dates.numel()):

    last_product_date_index = torch.searchsorted(simulated_fixing_dates, ccr_dates[value_date_index], right=True) - 1

    if last_product_date_index >= 0:
      future_cum_product_in_ccr_dates[:, value_date_index] = future_cum_product_in_product_dates[:, last_product_date_index]
    else:
      future_cum_product_in_ccr_dates[:, value_date_index] = 1.0

    averaging_dates = product_dates[1:]
    pending_product_dates = averaging_dates[averaging_dates > ccr_dates[value_date_index]]

    product_in_ccr_dates[:,value_date_index] = product_in_ccr_dates[:,value_date_index] ** (len(pending_product_dates) / (num_assets * num_asian_dates))

    if product_dates[0] > ccr_dates[value_date_index]: # Forward start product as of valuation date
      pending_times_array = pending_product_dates - product_dates[0]
    else:
      pending_times_array = pending_product_dates - ccr_dates[value_date_index]
      
    if pending_times_array.numel() == 0:
      continue

    mu[value_date_index] = drift_sum * torch.sum(pending_times_array) / (num_assets * num_asian_dates)

    xx, yy = torch.meshgrid(pending_times_array, pending_times_array, indexing='ij')
    z = torch.minimum(xx, yy)
    V[value_date_index] = torch.sum(cov_matrix) * torch.sum(z) / (
        num_assets * num_assets * num_asian_dates * num_asian_dates)
    
 

  forward = (current_prod * future_cum_product_in_ccr_dates)* product_in_ccr_dates * torch.exp((mu + 0.5 * V).unsqueeze(0))

  time_to_payment = product_dates[-1] - ccr_dates
  remaining_maturity = time_to_payment.clamp_min(0)

  vol_per_date = torch.sqrt(V / torch.clamp(remaining_maturity, min=1e-12))

  option_values = black_vectorized(
      forward,
      strike,
      remaining_maturity.unsqueeze(0),
      risk_free_rate,
      vol_per_date.unsqueeze(0),
      IsCall,
      device=price_history.device,
      dtype=price_history.dtype,
  )

  # Black returns undiscounted intrinsic value when variance is zero.
  discount = torch.exp(-risk_free_rate * remaining_maturity)
  option_values = torch.where(V == 0, option_values * discount, option_values)
  option_values = option_values.masked_fill(time_to_payment < 0, 0.0)

  if keep_feature_dim:
    return option_values.unsqueeze(-1)

  return option_values


class BasketGeomAsian:
  def __init__(
      self, risk_free_rate, num_assets, assets_vol, assets_correl,
      IsCall, ccr_dates, ccr_indexes, product_dates,
      product_indexes, current_geom_average=None, first_fixing=None,
      device=None, dtype=None, keep_feature_dim=True, strike=1.0,
  ):
    self.risk_free_rate = risk_free_rate
    self.num_assets = num_assets
    self.assets_vol = assets_vol
    self.assets_correl = assets_correl
    self.IsCall = IsCall
    self.ccr_dates = ccr_dates
    self.ccr_indexes = ccr_indexes
    self.product_dates = product_dates
    self.product_indexes = product_indexes
    self.current_geom_average = current_geom_average
    self.first_fixing = first_fixing
    self.device = device
    self.dtype = dtype
    self.keep_feature_dim = keep_feature_dim
    self.strike = strike

  def calc_NPV_paths(self, price_history):
    return basket_geom_asian_vectorized_generalized(
        self.risk_free_rate, self.num_assets, self.assets_vol,
        self.assets_correl, price_history, self.IsCall,
        self.ccr_dates, self.ccr_indexes, self.product_dates,
        self.product_indexes, self.current_geom_average, self.first_fixing,
        device=self.device, dtype=self.dtype,
        keep_feature_dim=self.keep_feature_dim, strike=self.strike,
    )


class ClosedFormPortfolio:
  def __init__(self, pricers):
    self.pricers = pricers

  def calc_NPV_paths(self, price_history):
    if not self.pricers:
      raise ValueError("The portfolio must contain at least one pricer")
    return sum(pricer.calc_NPV_paths(price_history) for pricer in self.pricers)
