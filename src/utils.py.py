def load_labels(path):

    labels = {}

    with open(path, "r") as f:

        for i, line in enumerate(f):

            labels[i] = line.strip()

    return labels
