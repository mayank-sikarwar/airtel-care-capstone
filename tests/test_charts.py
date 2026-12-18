import pandas as pd
import matplotlib.pyplot as plt
from charts import plot_resolution_by_category, plot_channel_counts


def test_resolution_by_category():
    df = pd.read_csv("data/clean/tickets.csv")
    closed = df[df["resolution_hours"].notna()]
    fig, ax = plot_resolution_by_category(closed)
    assert ax.get_title() == "Ticket Resolution Hours by Category"
    assert ax.get_xlabel() == "Category"
    assert ax.get_ylabel() == "Resolution Hours"
    assert len(ax.get_xticklabels()) == closed["category"].nunique()
    plt.close(fig)


def test_channel_counts():
    df = pd.read_csv("data/clean/tickets.csv")
    fig, ax = plot_channel_counts(df)
    assert ax.get_title() == "Ticket Count by Channel"
    assert len(ax.patches) == df["channel"].nunique()
    plt.close(fig)
