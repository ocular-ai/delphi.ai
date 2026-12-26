# Author: pstefanou12@
"""How many Monte Carlo draws a step uses, grown once their noise dominates.

The squared decrement ``g^T H^-1 g`` of a gradient estimated from m draws
cannot fall much below ``2 k / m`` for k parameters, however close the
iterate is to the optimum. Few draws therefore suffice far from it, and only
more draws make progress near it.
"""


class DrawBudget:
    """The draws behind each estimate of one fit.

    Attributes:
        draws: The draws the next estimate uses.
        limit: The most it may use.
    """

    def __init__(self, draws: int, limit: int):
        """Start a budget.

        Args:
            draws: The draws of the first estimate, positive.
            limit: The most any may use; one below ``draws`` never grows.

        Raises:
            ValueError: If draws is not positive.
        """
        if draws < 1:
            raise ValueError(f"draws must be positive; got {draws}.")
        self.draws: int = draws
        self.limit: int = limit

    def noise_floor(self, num_params: int) -> float:
        """Return the squared decrement the draws' noise alone gives.

        Args:
            num_params: The number of parameters k.

        Returns:
            ``2 k / draws``.
        """
        return 2.0 * num_params / self.draws

    def grow(self, squared_decrement: float, num_params: int) -> bool:
        """Double the draws, up to the limit, if noise dominates a step.

        Args:
            squared_decrement: What the step measured.
            num_params: The number of parameters k.

        Returns:
            Whether the draws changed.
        """
        if squared_decrement > self.noise_floor(num_params) or self.draws >= self.limit:
            return False
        self.draws = min(2 * self.draws, self.limit)
        return True

    def attainable(self, tolerance: float, num_params: int) -> float:
        """Return the smallest tolerance on the squared decrement to ask for.

        Args:
            tolerance: The wanted tolerance.
            num_params: The number of parameters k.

        Returns:
            ``tolerance``, raised to the noise floor once the draws are at
            their limit.
        """
        if self.draws < self.limit:
            return tolerance
        return max(tolerance, self.noise_floor(num_params))
