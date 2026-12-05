import numpy as np
from numpy import float64 as f64


def beta(Gamma: f64) -> f64:
    """Calculate the beta factor from the Lorentz factor Gamma.

    Args:
        Gamma (f64): The Lorentz factor.

    Returns:
        beta (f64): The beta factor, which is the ratio of the particle's velocity to the speed of light.
    """
    return np.sqrt(1 - 1 / Gamma**2)

def Gamma(beta: f64) -> f64:
    """Calculate the Lorentz factor Gamma from the beta factor.

    Args:
        beta (f64): The beta factor, which is the ratio of the particle's velocity to the speed of light.

    Returns:
        Gamma (f64): The Lorentz factor.
    """
    return 1 / np.sqrt(1 - beta**2)

def m_decleration(M0:f64, Gamma:f64) -> f64:
    """Calculate the decelerated mass of a particle given its rest mass and Lorentz factor.

    Args:
        M0 (f64): The rest mass of the particle.
        Gamma (f64): The Lorentz factor.

    Returns:
        M (f64): The decelerated mass of the particle.
    """
    return 3*M0/2/Gamma


class HydroDynamics:
    """经典/相对论流体力学辅助类"""

    @classmethod
    def show_shock_jump_conditions(cls):
        """在 notebook 显示激波方程 / Display stored shock-jump equations in a notebook.

        使用 IPython.display 的 Math/display 产生展示副作用，无参数计算，
        返回 None。不求解流体状态，也不校验某个观测的适用条件。
        Display the stored equations through IPython Math/display and return None.
        No flow-state solution or observational applicability check is performed."""
        from IPython.display import display, Math
        display(Math(r"\text{激波跳变条件（Rankine-Hugoniot conditions）:}"))
        eqs = [
            r"\frac{\rho_2}{\rho_1} = \frac{v_1}{v_2} = \frac{(\hat{\gamma}+1)M_1^2}{(\hat{\gamma}-1)M_1^2+2}",
            r"\frac{p_2}{p_1} = \frac{2\hat{\gamma} M_1^2 - \hat{\gamma} + 1}{\hat{\gamma} + 1}",
            r"\frac{T_2}{T_1} = \frac{p_2 \rho_1}{p_1 \rho_2} = \frac{(2\hat{\gamma} M_1^2 - \hat{\gamma} + 1)[(\hat{\gamma}-1)M_1^2+2]}{(\hat{\gamma}+1)^2 M_1^2}"
        ]
        for eq in eqs:
            display(Math(eq))


class SFH:
    def __init__(self):
        """初始化尚未实现的 SFH 占位类 / Initialize the currently empty SFH placeholder.

        当前只有 pass，不提供星形成历史推断或演化计算。
        The body is pass; no star-formation-history inference or evolution calculation."""
        pass
