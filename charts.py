import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_resolution_by_category(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="category", y="resolution_hours", ax=ax)
    ax.set_title("Ticket Resolution Hours by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Resolution Hours")
    return fig, ax


def plot_channel_counts(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["channel"].value_counts()
    ax.bar(counts.index, counts.values)
    ax.set_title("Ticket Count by Channel")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Count")
    return fig, ax
