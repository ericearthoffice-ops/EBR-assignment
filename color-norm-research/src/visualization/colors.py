"""Color schemes and palettes for consistent visualizations."""

import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

# Method colors (for 4 normalization methods)
METHOD_COLORS = {
    'baseline': '#7f7f7f',    # Gray - no normalization
    'macenko': '#1f77b4',     # Blue - Macenko
    'reinhard': '#2ca02c',    # Green - Reinhard
    'vahadane': '#d62728',    # Red - Vahadane
}

# Alternative lighter versions for filled areas
METHOD_COLORS_LIGHT = {
    'baseline': '#bfbfbf',
    'macenko': '#aec7e8',
    'reinhard': '#98df8a',
    'vahadane': '#ff9896',
}

# Class colors (for 9 tissue types)
# Using a qualitative palette for distinct, easily distinguishable colors
CLASS_COLORS = {
    'ADI': '#e377c2',      # Pink - Adipose tissue
    'BACK': '#7f7f7f',     # Gray - Background
    'DEB': '#bcbd22',      # Olive - Debris
    'LYM': '#17becf',      # Cyan - Lymphocytes
    'MUC': '#ff7f0e',      # Orange - Mucus
    'MUS': '#8c564b',      # Brown - Muscle
    'NORM': '#2ca02c',     # Green - Normal colon mucosa
    'STR': '#9467bd',      # Purple - Stroma
    'TUM': '#d62728',      # Red - Tumor epithelium
}

# Sequential colormaps (for heatmaps, single-variable encoding)
SEQUENTIAL_CMAP = 'Blues'  # For accuracy, F1, etc. (0 to 1)
SEQUENTIAL_CMAP_ALT = 'viridis'  # Alternative with better perceptual uniformity

# Diverging colormaps (for difference plots, improvement metrics)
DIVERGING_CMAP = 'RdYlGn'  # Red (negative) to Yellow (neutral) to Green (positive)
DIVERGING_CMAP_ALT = 'coolwarm'  # Blue (negative) to Red (positive)

# Color palettes for line plots
METHOD_PALETTE = [METHOD_COLORS[m] for m in ['baseline', 'macenko', 'reinhard', 'vahadane']]
CLASS_PALETTE = [CLASS_COLORS[c] for c in ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']]

# Significance level colors for statistical tests
SIGNIFICANCE_COLORS = {
    'significant': '#d62728',      # Red - statistically significant
    'not_significant': '#7f7f7f',  # Gray - not significant
    'threshold': '#1f77b4',        # Blue - threshold line
}


def get_method_color(method_name: str, light: bool = False) -> str:
    """Get color for a specific normalization method.

    Args:
        method_name: Name of method ('baseline', 'macenko', 'reinhard', 'vahadane')
        light: If True, return lighter version of color

    Returns:
        Hex color string

    Examples:
        >>> get_method_color('baseline')
        '#7f7f7f'
        >>> get_method_color('macenko', light=True)
        '#aec7e8'
    """
    colors = METHOD_COLORS_LIGHT if light else METHOD_COLORS
    return colors.get(method_name.lower(), '#000000')


def get_class_color(class_name: str) -> str:
    """Get color for a specific tissue class.

    Args:
        class_name: Name of tissue class ('ADI', 'BACK', etc.)

    Returns:
        Hex color string

    Examples:
        >>> get_class_color('TUM')
        '#d62728'
    """
    return CLASS_COLORS.get(class_name.upper(), '#000000')


def get_method_palette(methods: List[str]) -> List[str]:
    """Get list of colors for given methods in order.

    Args:
        methods: List of method names

    Returns:
        List of hex color strings

    Examples:
        >>> get_method_palette(['baseline', 'macenko'])
        ['#7f7f7f', '#1f77b4']
    """
    return [get_method_color(m) for m in methods]


def get_class_palette(classes: List[str]) -> List[str]:
    """Get list of colors for given classes in order.

    Args:
        classes: List of class names

    Returns:
        List of hex color strings

    Examples:
        >>> get_class_palette(['ADI', 'BACK', 'TUM'])
        ['#e377c2', '#7f7f7f', '#d62728']
    """
    return [get_class_color(c) for c in classes]


def create_custom_cmap(colors: List[str], name: str = 'custom') -> plt.cm.colors.LinearSegmentedColormap:
    """Create custom colormap from list of colors.

    Args:
        colors: List of hex color strings
        name: Name for the colormap

    Returns:
        LinearSegmentedColormap object

    Examples:
        >>> cmap = create_custom_cmap(['#ffffff', '#1f77b4', '#000000'])
        >>> plt.imshow(data, cmap=cmap)
    """
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


if __name__ == '__main__':
    # Demonstrate color schemes
    import matplotlib.pyplot as plt
    import numpy as np

    print("Color Normalization Research - Color Schemes\n")

    # Method colors
    print("Method Colors:")
    for method, color in METHOD_COLORS.items():
        print(f"  {method:12s}: {color}")

    # Class colors
    print("\nClass Colors:")
    for class_name, color in CLASS_COLORS.items():
        print(f"  {class_name:6s}: {color}")

    # Create visualization of color schemes
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    # Plot 1: Method colors
    methods = list(METHOD_COLORS.keys())
    colors = list(METHOD_COLORS.values())
    axes[0].bar(range(len(methods)), [1]*len(methods), color=colors, edgecolor='black', linewidth=2)
    axes[0].set_xticks(range(len(methods)))
    axes[0].set_xticklabels(methods, fontsize=12)
    axes[0].set_ylabel('Color', fontsize=12)
    axes[0].set_title('Method Colors', fontsize=14, fontweight='bold')
    axes[0].set_ylim([0, 1.2])

    # Plot 2: Class colors
    classes = list(CLASS_COLORS.keys())
    colors = list(CLASS_COLORS.values())
    axes[1].bar(range(len(classes)), [1]*len(classes), color=colors, edgecolor='black', linewidth=2)
    axes[1].set_xticks(range(len(classes)))
    axes[1].set_xticklabels(classes, fontsize=12)
    axes[1].set_ylabel('Color', fontsize=12)
    axes[1].set_title('Tissue Class Colors', fontsize=14, fontweight='bold')
    axes[1].set_ylim([0, 1.2])

    plt.tight_layout()
    plt.savefig('color_schemes.png', dpi=150, bbox_inches='tight')
    print("\nColor scheme visualization saved to: color_schemes.png")
    plt.show()
