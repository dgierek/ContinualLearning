import torch
import torch.nn as nn
import numpy as np

criterion = torch.nn.CrossEntropyLoss()

def evaluate(model, test_dataset, criterion):
    # calculating test loss/accuracy
    model.eval()

    test_total_loss = 0.0  # Accumulate batch losses
    test_correct = 0  # Count correct predictions
    test_total = 0  # Count total samples

    for x_test, y_test in test_dataset:
        # Forward pass: model outputs raw logits
        test_logits = model(x_test.unsqueeze(0))

        y_test_tensor = torch.tensor([y_test], dtype=torch.long)

        # Compute loss for this batch
        test_loss = criterion(test_logits, y_test_tensor)

        # Track loss
        test_total_loss += test_loss.item()

        # Compute predictions: argmax over class dimension
        test_preds = test_logits.argmax(dim=1)

        # Count correct predictions
        # print('test prediction:', np.array(test_preds), 'correct answer', y_test)
        test_correct += (test_preds == y_test).sum().item()
        test_total += y_test_tensor.size(0)

    return test_total_loss / len(test_dataset), test_correct / test_total

def train_one_epoch(model, dataloader, optimizer, device):
    # Put model into training mode (important for dropout/batchnorm)
    model.train()

    total_loss = 0.0      # Accumulate batch losses
    correct = 0           # Count correct predictions
    total = 0             # Count total samples

    # Iterate over batches
    for x, y in dataloader:
        # Move data to GPU/CPU
        x, y = x.to(device), y.to(device)

        # Reset gradients from previous step
        optimizer.zero_grad()

        # Forward pass: model outputs raw logits
        logits = model(x)

        # Compute loss for this batch
        loss = criterion(logits, y)

        # Backpropagate gradients
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Track loss
        total_loss += loss.item()

        # Compute predictions: argmax over class dimension
        preds = logits.argmax(dim=1)

        # Count correct predictions
        correct += (preds == y).sum().item()
        total += y.size(0)

    # Average loss over batches, accuracy over all samples
    return total_loss / len(dataloader), correct / total

def train_one_epoch_ewc(model, dataloader, optimizer, device, ewc_list, lambda_ewc, criterion):
    model.train()

    total_loss = 0.0  # Accumulate batch losses
    correct = 0  # Count correct predictions
    total = 0  # Count total samples
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)

        if ewc_list:
            reg = sum(ewc.penalty(model) for ewc in ewc_list)
            # print('Standard loss', loss)
            # print('EWC loss', reg)
            loss += 0.5 * lambda_ewc * reg
            # print('Total loss', loss)

        loss.backward()

        # before = {
        #     n: p.detach().clone()
        #     for n, p in model.named_parameters()
        # }

        optimizer.step()

        # for n, p in model.named_parameters():
        #     update = p.detach() - before[n]
        #
        #     print(
        #         n,
        #         "update_mean =", update.abs().mean().item(),
        #         "update_max =", update.abs().max().item()
        #     )

        # Track loss
        total_loss += loss.item()

        # Compute predictions: argmax over class dimension
        preds = logits.argmax(dim=1)

        # Count correct predictions
        correct += (preds == y).sum().item()
        total += y.size(0)

    # Average loss over batches, accuracy over all samples
    return total_loss / len(dataloader), correct / total

def train_one_epoch_ewc_first_session(model, dataloader, optimizer, device, criterion, task_classes, masking=True):
    model.train()

    total_loss = 0.0  # Accumulate batch losses
    correct = 0  # Count correct predictions
    total = 0  # Count total samples

    task_classes = torch.tensor(task_classes, device=device)

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        if masking:
            # Keep only logits belonging to the current task
            task_logits = logits[:, task_classes]
            # Cross Entropy now acts as if this were a 2-class classifier
            # None adds dimensions so PyTorch broadcasts the comparison across every label and every class
            y_local = (y[:, None] == task_classes[None, :]).long().argmax(dim=1)
        else:
            task_logits = logits
            y_local=y

        loss = criterion(task_logits, y_local)

        loss.backward()

        optimizer.step()

        # Track loss
        total_loss += loss.item()

        # Compute predictions: argmax over class dimension
        preds = task_logits.argmax(dim=1)

        # Count correct predictions
        correct += (preds == y_local).sum().item()
        total += y_local.size(0)

    # Average loss over batches, accuracy over all samples
    return total_loss / len(dataloader), correct / total

def train_one_epoch_ewc_second_session(model, dataloader, optimizer, device, criterion, task_classes, lambda_ewc,
                                       ewc=[], masking=True):
    model.train()

    total_loss = 0.0  # Accumulate batch losses
    correct = 0  # Count correct predictions
    total = 0  # Count total samples

    task_classes = torch.tensor(task_classes, device=device)

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        if masking:
            # Keep only logits belonging to the current task
            task_logits = logits[:, task_classes]
            # Cross Entropy now acts as if this were a 2-class classifier
            # None adds dimensions so PyTorch broadcasts the comparison across every label and every class
            y_local = (y[:, None] == task_classes[None, :]).long().argmax(dim=1)
        else:
            task_logits = logits
            y_local=y

        loss = criterion(task_logits, y_local)

        if ewc:
            reg = ewc.penalty(model)
            # print('Standard loss', loss)
            # print('EWC loss', reg)
            loss += 0.5 * lambda_ewc * reg
            # print('Total loss', loss)

        loss.backward()

        optimizer.step()

        # Track loss
        total_loss += loss.item()

        # Compute predictions: argmax over class dimension
        preds = task_logits.argmax(dim=1)

        # Count correct predictions
        correct += (preds == y_local).sum().item()
        total += y_local.size(0)

    # Average loss over batches, accuracy over all samples
    return total_loss / len(dataloader), correct / total

