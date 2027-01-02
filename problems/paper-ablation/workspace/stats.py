"""Critical values for a 95% interval. You do not need to change this file."""

_T95 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


def t95(degrees_of_freedom):
    """Two-sided 95% value of Student's t, for 1 to 30 degrees of freedom."""
    return _T95[degrees_of_freedom - 1]
