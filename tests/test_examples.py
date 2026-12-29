"""The examples that need no trajectory: water next to experiment, and the config with three nuclei."""
from pathlib import Path

from md2nmrdp import NMRD

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_water_quickstart_gives_the_rates_of_the_readme():
    profile = NMRD(EXAMPLES / "water/quickstart.yaml").run()
    for T, rates in ((273, (0.670, 0.381, 0.289)), (298, (0.315, 0.176, 0.139))):     # Paschek 2024, N = 8192, within 1 %
        t = profile.sel(nucleus="H", temperature=T).table(split="contribution")
        for part, rate in zip(("total", "intra", "inter"), rates):
            assert abs(t[part][0] - rate) < 0.001, (T, part)


def test_ionic_liquid_config_is_valid():
    assert len(NMRD(EXAMPLES / "spin_baths/ionic_liquid.yaml").config["pairs"]) == 9


def test_figures_leave_the_settings_of_the_user_alone():
    import matplotlib
    matplotlib.use("Agg")
    before = matplotlib.rcParams["font.family"], matplotlib.rcParams["xtick.direction"]
    ax = NMRD(EXAMPLES / "water/quickstart.yaml").run().plot().axes[0]
    assert ax.xaxis.label.get_fontfamily() == ["STIXGeneral"]
    assert (matplotlib.rcParams["font.family"], matplotlib.rcParams["xtick.direction"]) == before
