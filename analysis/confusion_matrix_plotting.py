import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, ConcatDataset

from analysis.plotting import set_standard_plot_params
from data.dataset import load_synthetic_k0_E0_data, load_training_data, load_synthetic_k0_E0_without_augmentation_data
from models.small_net import CVMidNet
from training.trainer import evaluate
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(model_path, testing_datasets):

    sample_x, _ = testing_datasets[0][0]
    in_channels = sample_x.shape[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CVMidNet(
      in_channels=in_channels,
      num_classes=4
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_dataset = ConcatDataset(testing_datasets)

    test_loader = DataLoader(
      test_dataset,
      batch_size=32,
      shuffle=False
    )

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
      for X, y in test_loader:
        X = X.to(device)
        y = y.to(device)

        outputs = model(X)
        predictions = outputs.argmax(dim=1)

        y_true.extend(y.cpu().numpy())
        y_pred.extend(predictions.cpu().numpy())

    labels = list(range(4))

    cm = confusion_matrix(
      y_true,
      y_pred,
      labels=labels
    )

    print(cm)

    disp = ConfusionMatrixDisplay(
      confusion_matrix=cm,
      display_labels=labels
    )

    disp.plot(
      cmap="Blues",
      values_format="d"
    )

    plt.xlabel("Predicted substance")
    plt.ylabel("True substance")
    plt.show()

if __name__ == "__main__":
    (substance0_train, substance1_train, substance2_train, substance3_train,
     substance0_test, substance1_test, substance2_test, substance3_test) = load_synthetic_k0_E0_data()

    model_path = r"C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results\model_EWC_second_session_300_epochs_E0_k0_0_3__1_2_lambda_10.pth"

    plot_confusion_matrix(model_path, testing_datasets=[substance0_test, substance1_test, substance2_test, substance3_test])
