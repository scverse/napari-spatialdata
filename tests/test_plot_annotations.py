import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from napari.layers import Labels
from napari.utils.events import EventedList
from scipy import sparse
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel, PointsModel, ShapesModel, TableModel

from napari_spatialdata._sdata_widgets import SdataWidget
from napari_spatialdata._view import QtAdataViewWidget

ELEMENTS = ["labels", "polygons", "points"]

# Values are given in the order of the spatial elements. The table itself is stored in a different order.
CATEGORIES = ["beta", "alpha", "beta", "gamma"]
CONTINUOUS = np.array([2.0, 8.0, 2.0, 5.0])
GENE = np.array([4.0, 1.0, 7.0, 1.0])
OTHER_LAYER = np.array([9.0, 3.0, 6.0, 9.0])
OBSM = np.array([0.0, 0.5, 2.0, 0.5])


def _make_sdata(element: str, annotated: bool = True, sparse_data: bool = False) -> SpatialData:
    annotations = {
        "df_category": pd.Categorical(CATEGORIES, categories=["alpha", "beta", "gamma"]),
        "df_value": CONTINUOUS.copy(),
    }
    if element == "labels":
        labels = Labels2DModel.parse(np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], dtype=np.int32))
        sdata = SpatialData(labels={element: labels})
    elif element == "polygons":
        data = pd.DataFrame(
            {
                **annotations,
                "geometry": [box(i * 3, 0, i * 3 + 2, 2) for i in range(4)],
            }
        )
        sdata = SpatialData(shapes={element: ShapesModel.parse(gpd.GeoDataFrame(data))})
    else:
        data = pd.DataFrame(
            {
                "x": [0.0, 3.0, 6.0, 9.0],
                "y": [0.0, 0.0, 0.0, 0.0],
                **annotations,
            }
        )
        sdata = SpatialData(points={element: PointsModel.parse(data)})

    if annotated:
        ids = np.arange(1, 5) if element == "labels" else np.arange(4)
        order = [2, 0, 3, 1]
        obs = pd.DataFrame(
            {
                "instance_id": ids,
                "region": pd.Categorical([element] * 4),
                "cell_type": pd.Categorical(CATEGORIES, categories=["alpha", "beta", "gamma"]),
                "score": CONTINUOUS.copy(),
            }
        )
        obs.index = [f"cell_{i}" for i in range(4)]
        X = np.column_stack([100.0 - GENE, GENE])
        other = np.column_stack([OTHER_LAYER * 2, OTHER_LAYER])
        adata = AnnData(
            X=sparse.csr_matrix(X) if sparse_data else X,
            obs=obs,
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
            obsm={
                "embedding": np.column_stack([100.0 - OBSM, OBSM]),
                "scores": pd.DataFrame({"first": 100.0 - OBSM, "second": OBSM.copy()}, index=obs.index),
            },
            layers={"normalized": sparse.csr_matrix(other) if sparse_data else other},
        )
        adata = adata[order].copy()
        sdata.tables["table"] = TableModel.parse(adata, region=element, region_key="region", instance_key="instance_id")
    return sdata


@pytest.fixture
def annotation_viewer(make_napari_viewer):
    viewer = make_napari_viewer()

    def load(element: str, annotated: bool = True, sparse_data: bool = False):
        sdata = _make_sdata(element, annotated=annotated, sparse_data=sparse_data)
        sdata_widget = SdataWidget(viewer, EventedList([sdata]))
        viewer.window.add_dock_widget(sdata_widget, name="SpatialData")
        widget = QtAdataViewWidget(viewer)
        viewer.window.add_dock_widget(widget)
        model = sdata_widget.viewer_model
        if element == "labels":
            model.add_sdata_labels(sdata, element, "global", False)
        elif element == "polygons":
            model.add_sdata_shapes(sdata, element, "global", False)
        else:
            model.add_sdata_points(sdata, element, "global", False)
        viewer.layers.selection.active = viewer.layers[element]
        widget._select_layer()
        return widget, viewer.layers[element]

    yield load
    viewer.close()


def _colors(layer) -> np.ndarray:
    if isinstance(layer, Labels):
        return np.asarray(layer.colormap.map(np.array([1, 2, 3, 4])))
    return np.asarray(layer.face_color)


def _plot(widget, name: str, attr: str, component: str | None = None) -> str:
    """Select an annotation through the view widget and return the feature name."""
    list_widget = {
        "obs": widget.obs_widget,
        "var": widget.var_widget,
        "obsm": widget.obsm_widget,
        "columns_df": widget.dataframe_columns_widget,
    }[attr]
    if attr == "var" and component is not None:
        widget.adata_layer_widget.setCurrentText(component)

    matches = [list_widget.item(i) for i in range(list_widget.count()) if list_widget.item(i).text() == name]
    assert len(matches) == 1, f"{name} not found in {attr}"
    item = matches[0]
    list_widget.clearSelection()
    item.setSelected(True)
    if attr == "obsm":
        list_widget.itemClicked.emit(item)
        if component is not None:
            widget.obsm_index_widget.setCurrentText(component)
    list_widget.itemDoubleClicked.emit(item)
    assert widget.model.color_by == name

    # For obsm, the feature name also includes the selected component.
    if attr == "obsm":
        return f"{name}_{list_widget.getIndex()}"
    return name


CATEGORICAL_CASES = [
    (element, attr, name)
    for element in ELEMENTS
    for attr, name in [("obs", "cell_type"), ("columns_df", "df_category")]
    # Labels are raster data and have no dataframe columns.
    if not (element == "labels" and attr == "columns_df")
]


@pytest.mark.parametrize(("element", "attr", "name"), CATEGORICAL_CASES)
def test_plot_categorical_annotations(annotation_viewer, element: str, attr: str, name: str):
    widget, layer = annotation_viewer(element)
    feature = _plot(widget, name, attr)
    colors = _colors(layer)

    assert list(layer.features[feature]) == (
        CATEGORIES if attr == "columns_df" else [CATEGORIES[i] for i in [2, 0, 3, 1]]
    )
    for i in range(4):
        for j in range(4):
            same = CATEGORIES[i] == CATEGORIES[j]
            assert np.allclose(colors[i], colors[j]) == same
    assert np.allclose(colors[:, 3], 1.0)

    # Plotting again should give the same colors.
    _plot(widget, name, attr)
    np.testing.assert_allclose(_colors(layer), colors)


CONTINUOUS_CASES = [
    ("obs", "score", None, CONTINUOUS, "obs"),
    ("var", "gene_b", None, GENE, "var-X"),
    ("var", "gene_b", "normalized", OTHER_LAYER, "var-layer"),
    ("obsm", "embedding", "1", OBSM, "obsm-array"),
    ("obsm", "scores", "second", OBSM, "obsm-dataframe"),
    ("columns_df", "df_value", None, CONTINUOUS, "dataframe"),
]


@pytest.mark.parametrize(
    ("element", "attr", "name", "component", "expected"),
    [
        pytest.param(element, attr, name, component, expected, id=f"{element}-{case}")
        for element in ELEMENTS
        for attr, name, component, expected, case in CONTINUOUS_CASES
        if not (element == "labels" and attr == "columns_df")
    ],
)
def test_plot_continuous_annotations(annotation_viewer, element, attr, name, component, expected):
    widget, layer = annotation_viewer(element)
    feature = _plot(widget, name, attr, component)

    normalized = (expected - expected.min()) / (expected.max() - expected.min())
    np.testing.assert_allclose(_colors(layer), plt.get_cmap("viridis")(normalized), atol=1e-6)
    stored = expected if attr == "columns_df" else expected[[2, 0, 3, 1]]
    np.testing.assert_allclose(np.asarray(layer.features[feature], dtype=float), stored)
    expected_index = [3, 1, 4, 2] if element == "labels" else [2, 0, 3, 1]
    if attr == "columns_df":
        expected_index = list(range(4))
    assert list(layer.features["index"]) == expected_index


@pytest.mark.parametrize("component", [None, "normalized"])
def test_plot_sparse_var_annotations(annotation_viewer, component):
    widget, layer = annotation_viewer("points", sparse_data=True)
    _plot(widget, "gene_b", "var", component)
    expected = GENE if component is None else OTHER_LAYER
    normalized = (expected - expected.min()) / (expected.max() - expected.min())
    np.testing.assert_allclose(_colors(layer), plt.get_cmap("viridis")(normalized), atol=1e-6)

    widget.adata_layer_widget.setCurrentText("X")
    _plot(widget, "gene_b", "var")
    normalized = (GENE - GENE.min()) / (GENE.max() - GENE.min())
    np.testing.assert_allclose(_colors(layer), plt.get_cmap("viridis")(normalized), atol=1e-6)


@pytest.mark.parametrize("element", ["polygons", "points"])
@pytest.mark.parametrize("name", ["df_category", "df_value"])
def test_plot_dataframe_annotations_without_table(annotation_viewer, element: str, name: str):
    widget, layer = annotation_viewer(element, annotated=False)
    widget.dataframe_columns_widget._onAction([name])
    colors = _colors(layer)
    values = CATEGORIES if name == "df_category" else list(CONTINUOUS)
    for i in range(4):
        for j in range(4):
            assert np.allclose(colors[i], colors[j]) == (values[i] == values[j])
    if name == "df_value":
        normalized = (CONTINUOUS - CONTINUOUS.min()) / (CONTINUOUS.max() - CONTINUOUS.min())
        np.testing.assert_allclose(colors, plt.get_cmap("viridis")(normalized), atol=1e-6)
