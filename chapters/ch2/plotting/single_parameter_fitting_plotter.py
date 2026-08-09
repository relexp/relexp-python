from pathlib import Path

import matplotlib.pyplot as plt

from chapters.ch2.domain.parameter_fitting.learning_rate_fitting_results import LearningRateFittingResults


def save_and_plot(results: LearningRateFittingResults, learning_rates: list[float], output_path: Path) -> None:
    fig, ax = plt.subplots()
    for learning_rate in learning_rates:
        outputs = results.get_outputs(learning_rate)
        ax.plot(range(len(outputs)), outputs, label=str(learning_rate))
    ax.set_xlabel("Iteration")
    ax.set_ylabel("w")
    ax.legend(title="learning rate")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.show()
