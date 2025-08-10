"""
Simple class to compute constraints from a set of posterior samples
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


class ConstraintCollection(object):
    """
    Class to hold multiple constraints.
    """

    def __init__(self):
        """
        Initialize an empty collection of constraints.
        """
        self.constraints = {}

    def add_constraint(self, name, samples):
        """
        Add a new constraint to the collection.
        """
        if name in self.constraints:
            raise ValueError(f"Constraint '{name}' already exists.")
        self.constraints[name] = Constraint(samples)

    def get_constraint(self, name):
        """
        Retrieve a constraint by name.
        """
        if name not in self.constraints:
            raise ValueError(f"Constraint '{name}' does not exist.")
        return self.constraints[name]

    def plot_all(self, param_1, param_2, levels=[0.95], gridsize=100, cmap="viridis"):
        """
        Plot all constraints in the collection for the specified parameters.
        """

        cmap = plt.get_cmap(cmap)
        clevels = np.linspace(0, 1, len(levels))
        colors = [cmap(l) for l in clevels]

        fig, ax = plt.subplots()
        for name, constraint in self.constraints.items():

            these_contours = constraint.contours
            if (param_1, param_2) in these_contours.keys():
                contours = these_contours[(param_1, param_2)][0]
                these_levels = these_contours[(param_1, param_2)][1]
                assert these_levels == levels
            else:
                contours = constraint.compute_2D(
                    param_1, param_2, levels=levels, gridsize=gridsize
                )
            for contour, lev, col in zip(contours, levels, colors):

                ax.plot(
                    contour.vertices[:, 0],
                    contour.vertices[:, 1],
                    color=col,
                )
        ax.set_xlabel(param_1)
        ax.set_ylabel(param_2)
        ax.legend()
        plt.title(f"2D Constraints for {param_1} vs {param_2}")
        plt.grid()
        return fig, ax


class Constraint(object):
    """
    Class to compute and plot constraints from posterior samples.
    """

    def __init__(self, samples):
        """
        Initialize the Constraint with posterior samples.

        Parameters:
        samples (dictionary): A dictionary containing posterior samples for various parameters.
        """
        self.samples = samples
        self.contours = {}

    def compute_2D(self, param_1, param_2, levels=[0.95], gridsize=100):
        """
        Compute the 2D constraints from the posterior samples.
        """

        if param_1 not in self.samples or param_2 not in self.samples:
            raise ValueError(
                f"Parameters {param_1} and {param_2} must be in the samples dictionary."
            )

        x = np.array(self.samples[param_1])
        y = np.array(self.samples[param_2])

        contours = self.__compute_2d_density_contour__(
            x, y, levels=levels, gridsize=gridsize
        )

        if not contours:
            raise ValueError(
                f"No contours computed for parameters {param_1} and {param_2}. "
                "Check the input samples and levels."
            )

        # Store the contours in the instance variable
        self.contours[(param_1, param_2)] = [contours, levels]

        return contours

    def plot_2D(
        self,
        param_1,
        param_2,
        levels=[0.95],
        gridsize=100,
        cmap="viridis",
    ):
        """
        Plot the 2D constraints for the specified parameters.
        """

        contours = self.compute_2D(param_1, param_2, levels=levels, gridsize=gridsize)

        if not contours:
            raise ValueError(
                "No contours computed. Check the input parameters and levels."
            )

        # get len(contours) points from a colormap
        # let's go with blues as default
        cmap = plt.get_cmap(cmap)
        clevels = np.linspace(0, 1, len(contours))
        colors = [cmap(l) for l in clevels]

        fig, ax = plt.subplots()
        for contour, lev, col in zip(contours, levels, colors):
            if contour is not None:
                # ax.add_patch(plt.Polygon(contour.vertices,
                #                         fc=col,
                #                         alpha=0.8)
                #            )
                ax.plot(
                    contour.vertices[:, 0],
                    contour.vertices[:, 1],
                    label=f"Level {lev}",
                    color=col,
                )
        ax.set_xlabel(param_1)
        ax.set_ylabel(param_2)
        ax.legend()
        plt.title(f"2D Constraints for {param_1} vs {param_2}")
        plt.grid()
        return fig, ax

    def __compute_2d_density_contour__(self, x, y, levels, gridsize=100):
        """
        Computes the contour enclosing a given confidence level from 2D samples.

        Parameters:
            x (array-like): Samples for the first parameter.
            y (array-like): Samples for the second parameter.
            levels (float or list): Confidence level(s) for the contour.
            gridsize (int): Number of points in each dimension for the grid.

        Returns:
            contour_path: A matplotlib Path object representing the density contour.
        """

        # 2D KDE

        xy = np.vstack([x, y])
        kde = gaussian_kde(xy)

        # Grid for evaluation
        xmin, xmax = x.min(), x.max()
        ymin, ymax = y.min(), y.max()
        xx, yy = np.meshgrid(
            np.linspace(xmin, xmax, gridsize), np.linspace(ymin, ymax, gridsize)
        )
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

        # Sort and find density threshold
        z_sorted = np.sort(zz.ravel())[::-1]
        cumsum = np.cumsum(z_sorted)
        cumsum /= cumsum[-1]

        contours = []

        for level in levels:
            threshold_idx = np.searchsorted(cumsum, level)
            threshold = z_sorted[threshold_idx]

            # Make contour at the threshold
            fig, ax = plt.subplots()
            cs = ax.contour(xx, yy, zz, levels=[threshold])
            ax.scatter(
                x, y, s=1, color="black", alpha=0.05
            )  # Optional: plot the points
            plt.close(fig)  # Prevent plot from showing

            # Extract the first contour path
            contour_path = None
            try:
                if cs.collections:
                    p = cs.collections[0].get_paths()
            except AttributeError:
                p = cs.get_paths()

            if p:
                contour_path = p[0]
            contours.append(contour_path)
        return contours
