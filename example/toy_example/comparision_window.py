if __package__:
    from .comparision_full import compare
else:
    from comparision_full import compare


if __name__ == "__main__":
    compare(sliding_window=True)
