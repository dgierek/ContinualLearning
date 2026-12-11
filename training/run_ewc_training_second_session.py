import torch
from torch import nn
from torch.utils.data import ConcatDataset

from analysis.plotting import plot_model_testing_accuracies_CL_scenario, plot_training_history
from data.dataset import load_synthetic_k0_E0_data, load_training_data, load_synthetic_k0_E0_Ru_data
from models.small_net import CVMidNet
from training.train_ewc import train_ewc, train_ewc_first_session, train_ewc_second_session
from tqdm import tqdm


if __name__ == "__main__":

    lambda_ewc = 1e10
    epochs = 300
    # -----------------------------
    # Load susbstance data
    # -----------------------------

    (substance0_train, substance1_train, substance2_train, substance3_train,
     substance0_test, substance1_test, substance2_test, substance3_test) = load_synthetic_k0_E0_data()

    dataset_desc = "E0_k0_0_3__1_2"
    task_classes = [1, 2]

    train_dataset = ConcatDataset([substance1_train, substance2_train])

    test_dataset = ConcatDataset([substance1_test, substance2_test])

    model_path = r"C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results\E0_k0_EWC_first_session\model_EWC_first_session_50_epochs_E0_k0_0_3.pth"

    device = "cuda" if torch.cuda.is_available() else "cpu"


    # Determine number of input channels
    sample_x, _ = substance0_train[0]
    in_channels = sample_x.shape[0]   # should be 2

    model = CVMidNet(
      in_channels=in_channels,
      num_classes=4
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    ewc = checkpoint['ewc']


    # Number of classes = 4 substances
    num_classes = 4

    model, history = train_ewc_second_session(
        model=model,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        epochs=epochs,
        lr=5e-4,
        criterion=nn.CrossEntropyLoss(),
        task_classes=task_classes,
        lambda_ewc=lambda_ewc,
        ewc=ewc
    )
    exponent = len(str(abs(int(lambda_ewc)))) - 1

    checkpoint = {
      "model_state_dict": model.state_dict(),
      'history'         : history,
      'ewc': ewc
    }

    torch.save(checkpoint, r'C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results'
                                             fr'\model_EWC_second_session_{epochs}_epochs_{dataset_desc}_lambda_{exponent}.pth')
    plot_training_history(history, save_path=r'C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results'
                                             fr'\loss_accuracy_plots_EWC_second_session_{epochs}_epochs_{dataset_desc}_lambda_{exponent}',
                          logscale=True)
