## Question 7

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

df = pd.read_csv("data/Q7_data.csv")

## Part A

print(df.shape)

crude = smf.ols("y ~ x", df).fit()

adjusted = smf.ols("y ~ x + z", df).fit()


## Part B

print(np.round([crude.params["x"], adjusted.params["x"]], 4))

print(np.round([crude.bse["x"], adjusted.bse["x"]], 4))

print(np.round(crude.conf_int().loc["x"], 4))

print(np.round(adjusted.conf_int().loc["x"], 4))


## Part C

reverse = smf.ols("y ~ z + x", df).fit()

print(anova_lm(adjusted, typ=1))

print(anova_lm(reverse, typ=1))


## Part D

print(np.max(np.abs(adjusted.fittedvalues - reverse.fittedvalues)))
