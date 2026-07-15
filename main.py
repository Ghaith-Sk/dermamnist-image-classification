import argparse

import numpy as np
from torchinfo import summary
import torch

from src.data import load_data
from src.methods.deep_network import MLP, CNN, Trainer
from src.utils import normalize_fn, append_bias_term, accuracy_fn, macrof1_fn, get_n_classes




def main(args):
    """
    The main function of the script. Do not hesitate to play with it
    and add your own code, visualization, prints, etc!

    Arguments:
        args (Namespace): arguments that were parsed from the command line (see at the end
                          of this file). Their value can be accessed as "args.argument".
    """

    ## 1. First, we load our data and flatten the images into vectors
    x_train, x_test, y_train, y_test = load_data()

    ## 2. Then we must prepare it. This is were you can create a validation set,
    #  normalize, add bias, etc.

    # Make a validation set
    if not args.test:
        ### WRITE YOUR CODE HERE
        from sklearn.model_selection import train_test_split
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=0.1, stratify=y_train, random_state=1
        )
    else:
        x_val, y_val = None, None

    ### WRITE YOUR CODE HERE to do any other data processing
    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, keepdims=True) + 1e-8
    x_train = normalize_fn(x_train, mu, sigma)
    x_test = normalize_fn(x_test, mu, sigma)
    if x_val is not None:
        x_val = normalize_fn(x_val, mu, sigma)

    ## 3. Initialize the method you want to use.
    print(f"Initializing model: {args.nn_type}")

    # Neural Networks (MS2)

    # Prepare the model (and data) for Pytorch
    # Note: you might need to reshape the data depending on the network you use!
    num_classes = get_n_classes(y_train)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    if args.nn_type == "mlp":
        x_train = x_train.reshape(len(x_train), -1)
        x_test = x_test.reshape(len(x_test), -1)
        input_dim = x_train.shape[1]
        model = MLP(input_size=input_dim, n_classes=num_classes)

    elif args.nn_type == "cnn":
        # Normalize per pixel (again, needed for CNN)
        mean_px = np.mean(x_train, axis=(0, 1, 2), keepdims=True)
        std_px = np.std(x_train, axis=(0, 1, 2), keepdims=True) + 1e-8
        x_train = normalize_fn(x_train, mean_px, std_px)
        x_test = normalize_fn(x_test, mean_px, std_px)

        if not args.test:
            val_cut = int(0.8 * len(x_train))
            x_val = x_train[val_cut:]
            y_val = y_train[val_cut:]
            x_train = x_train[:val_cut]
            y_train = y_train[:val_cut]
        else:
            x_val, y_val = x_test, y_test

        # Reshape for CNN
        x_train = x_train.transpose(0, 3, 1, 2)
        x_val = x_val.transpose(0, 3, 1, 2)
        x_test = x_test.transpose(0, 3, 1, 2)

        model = CNN(input_channels=x_train.shape[1], n_classes=num_classes)

    summary(model)
    method = Trainer(model, lr=args.lr, epochs=args.max_iters, batch_size=args.nn_batch_size)

    ## 4. Train and evaluate the method

    # Fit (:=train) the method on the training data
    train_preds = method.fit(x_train, y_train)

    # Predict on unseen data
    test_preds = method.predict(x_test)

    ## Report results: performance on train and valid/test sets
    acc_train = accuracy_fn(train_preds, y_train)
    f1_train = macrof1_fn(train_preds, y_train)
    print(f"\nTrain set: accuracy = {acc_train:.3f}% - F1-score = {f1_train:.6f}")

    acc_test = accuracy_fn(test_preds, y_test)
    f1_test = macrof1_fn(test_preds, y_test)
    print(f"Validation set:  accuracy = {acc_test:.3f}% - F1-score = {f1_test:.6f}")


    ### WRITE YOUR CODE HERE if you want to add other outputs, visualization, etc.


if __name__ == '__main__':
    # Definition of the arguments that can be given through the command line (terminal).
    # If an argument is not given, it will take its default value as defined below.
    parser = argparse.ArgumentParser()
    # Feel free to add more arguments here if you need!

    # MS2 arguments
    parser.add_argument('--data', default="dataset", type=str, help="path to your dataset")
    parser.add_argument('--nn_type', default="mlp",
                        help="which network architecture to use, it can be 'mlp' | 'transformer' | 'cnn'")
    parser.add_argument('--nn_batch_size', type=int, default=64, help="batch size for NN training")
    parser.add_argument('--device', type=str, default="cpu",
                        help="Device to use for the training, it can be 'cpu' | 'cuda' | 'mps'")

    parser.add_argument('--lr', type=float, default=1e-5, help="learning rate for methods with learning rate")
    parser.add_argument('--max_iters', type=int, default=100, help="max iters for methods which are iterative")
    parser.add_argument('--test', action="store_true",
                        help="train on whole training data and evaluate on the test data, otherwise use a validation set")

    # "args" will keep in memory the arguments and their values,
    # which can be accessed as "args.data", for example.
    args = parser.parse_args()
    main(args)
