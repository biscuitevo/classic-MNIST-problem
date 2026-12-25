# MNIST

A Python project for recognizing handwritten digits from 0 to 9. The neural network is implemented in NumPy. It takes a 28×28-pixel image and predicts a probability for each digit.

## Setup and usage

With Python 3 installed, open PowerShell in the `MNIST` folder and run:

```powershell
python -m pip install -r requirements.txt
python main.py
```

The MNIST dataset is included in `data/`. Each run trains the model from scratch for two epochs on 60,000 images, then evaluates it on 10,000 test images and prints the number of correct predictions out of 10,000.

## Try your own image

1. Save a PNG with a single white digit on a black background in `user_files/`.
2. When prompted after training and evaluation, enter the filename, including the extension. You can also try the included `example2.png`.
3. The program prints the predicted digit and the probabilities for all ten digits. Enter `0` to exit.

Images are automatically converted to grayscale and resized to 28×28 pixels.

## License

The project code is licensed under the [MIT License](LICENSE). The [MNIST database of handwritten digits](https://github.com/cvdfoundation/mnist), copyright Yann LeCun and Corinna Cortes, is distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
