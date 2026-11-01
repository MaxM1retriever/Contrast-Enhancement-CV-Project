# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt


# %% [markdown]
# ## Histogram Analysis

# %%
def hist_count(img: np.ndarray):
    """
    Computes the histogram count of the input grayscale image.

    Parameters:
    img (np.ndarray): Input grayscale image.

    Returns:
    np.ndarray: Histogram count of pixel intensities.
    """
    return np.bincount(img.flatten(), minlength=256)

def hist_cdf(hist_count: np.ndarray):
    """
    Computes the cumulative distribution function (CDF) of the histogram count.

    Parameters:
    hist_count (np.ndarray): Histogram count of pixel intensities.

    Returns:
    np.ndarray: CDF normalized to 1.
    """
    return np.cumsum(hist_count) / np.sum(hist_count)

def hist_stats(img: np.ndarray):
    """
    Computes the mean and standard deviation of the input grayscale image.

    Parameters:
    img (np.ndarray): Input grayscale image.

    Returns:
    tuple: Mean and standard deviation of pixel intensities.
    """
    return np.mean(img), np.std(img), np.percentile(img, 1), np.percentile(img, 99)

def hist_analysis(img_path: str):
    """
    Analyzes the histogram of an image and returns its statistics.

    Reads an image as grayscale from the specified path, computes its histogram count, cumulative distribution function (CDF), mean, standard deviation, minimum, and maximum pixel values.
    
    Returns:
    dict: 
        {
            "bin_count": Histogram count of pixel intensities,
            "cdf": Cumulative distribution function of pixel intensities,
            "mean": Mean pixel intensity,
            "std": Standard deviation of pixel intensities,
            "min": Minimum pixel intensity (1st percentile),
            "max": Maximum pixel intensity (99th percentile)
        }
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found or unable to read.")

    y_bincount = hist_count(img)
    y_cdf = hist_cdf(y_bincount)
    y_mean, y_std, y_min, y_max = hist_stats(img)

    return {
        "bin_count": y_bincount,
        "cdf": y_cdf,
        "mean": y_mean,
        "std": y_std,
        "min": y_min,
        "max": y_max
    }



# %%
stats_dict = hist_analysis("images.jpg")

plt.figure(figsize=(32, 6))
plt.subplot(1, 2, 1)
plt.bar(range(256), stats_dict["bin_count"], edgecolor='black', color='blue')
plt.title("Histogram Count")
plt.xlabel("Pixel Intensity")
plt.ylabel("Count")
plt.subplot(1,2,2)
plt.plot(stats_dict["cdf"], color='blue')
plt.title("Cumulative Distribution Function")
plt.xlabel("Pixel Intensity")
plt.ylabel("Cumulative Probability")
plt.tight_layout()
plt.show()



