from typing import Union, Sequence
import matplotlib.pyplot as plt
import torch
from torchvision import transforms

def show_images(
    images: Union[torch.Tensor, Sequence[torch.Tensor]],
    num_samples: int = 10,
    cmap: str = "gray",
) -> None:
    """Display a row of images from a tensor batch or a list of tensors.

    Parameters
    ----------
    images : torch.Tensor | Sequence[torch.Tensor]
        • A single tensor of shape ``(N, C, H, W)`` or ``(N, H, W)``
        • Or an iterable of individual image tensors / ``(image, label)`` tuples
          (like a PyTorch Dataset).
    num_samples : int
        Maximum number of images to display.
    cmap : str
        Matplotlib colormap name (e.g. ``"gray"``, ``"viridis"``).
    """
    plt.figure(figsize=(16, 1))

    for i, item in enumerate(images):
        if i == num_samples:
            break

        # Handle (image, label) tuples coming from a Dataset
        img = item[0] if isinstance(item, (tuple, list)) else item

        # Ensure we have a plain 2-D or 3-D numpy-friendly array
        img = img.detach().cpu().squeeze()

        plt.subplot(1, num_samples, i + 1)
        plt.imshow(img, cmap=cmap)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def show_tensor_image(image: torch.Tensor) -> None:
    """
    convert tensor images to the format of an image on the CPU.
    """
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),
        transforms.Lambda(lambda t: torch.minimum(torch.tensor([1]), t)),
        transforms.Lambda(lambda t: torch.maximum(torch.tensor([0]), t)),
        transforms.ToPILImage(),
    ])
    plt.imshow(reverse_transforms(image[0].detach().cpu()))


@torch.no_grad()
def plot_sample(model: torch.nn.Module, imgs: torch.Tensor, imgs_noisy: torch.Tensor) -> None:
    # Take first image of batch
    imgs = imgs[[0], :, :, :]
    imgs_pred = model(imgs_noisy)

    nrows = 1
    ncols = 3
    samples = {
        "Original" : imgs,
        "Noise Added" : imgs_noisy,
        "Predicted Original" : imgs_pred
    }
    for i, (title, img) in enumerate(samples.items()):
        ax = plt.subplot(nrows, ncols, i+1)
        ax.set_title(title)
        show_tensor_image(img)
    plt.show()