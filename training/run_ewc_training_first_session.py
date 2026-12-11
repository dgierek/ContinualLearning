import torch
from torch import nn
from torch.utils.data import ConcatDataset

from analysis.plotting import plot_model_testing_accuracies_CL_scenario, plot_training_history
from data.dataset import load_synthetic_k0_E0_data, load_training_data, load_synthetic_k0_E0_Ru_data
from training.train_ewc import train_ewc, train_ewc_first_session
from tqdm import tqdm


if __name__ == "__main__":

    epochs = 50
    # -----------------------------
    # Load susbstance data
    # -----------------------------

    (substance0_train, substance1_train, substance2_train, substance3_train,
     substance0_test, substance1_test, substance2_test, substance3_test) = load_synthetic_k0_E0_data()

    dataset_desc = "E0_k0_2_3"
    task_classes = [2, 3]

    train_dataset = ConcatDataset([substance2_train, substance3_train])

    test_dataset = ConcatDataset([substance2_test, substance3_test])

    # Number of classes = 4 substances
    num_classes = 4

    # Determine number of input channels
    sample_x, _ = substance0_train[0]
    in_channels = sample_x.shape[0]   # should be 2

    model, history, ewc = train_ewc_first_session(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        num_classes=num_classes,
        in_channels=in_channels,
        epochs=epochs,
        lr=5e-4,
        criterion=nn.CrossEntropyLoss(),
        task_classes=task_classes
    )

    checkpoint = {
      "model_state_dict": model.state_dict(),
      'history'         : history,
      'ewc': ewc
    }

    torch.save(checkpoint, r'C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results'
                                             fr'\model_EWC_first_session_{epochs}_epochs_{dataset_desc}.pth')
    plot_training_history(history, save_path=r'C:\Users\Public\Desktop\Praktyki IChF\ContinualLearning\training\results'
                                             fr'\loss_accuracy_plots_EWC_first_session_{epochs}_epochs_{dataset_desc}',
                          logscale=True)
