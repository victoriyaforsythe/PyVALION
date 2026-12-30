#!/usr/bin/env python
# --------------------------------------------------------
"""Unit tests for PyVALION.library functions."""

import datetime
import inspect
import io
import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
import re
import warnings

import PyVALION.library as pyvalion_library
from PyVALION.library import apply_median_filter
from PyVALION.library import bilinear_weights
from PyVALION.library import compute_jason_tec
from PyVALION.library import compute_lanczos_kernel
from PyVALION.library import concat_data_dicts
from PyVALION.library import downsample_dict
from PyVALION.library import extract_cycle_number
from PyVALION.library import extract_first_date
from PyVALION.library import fill_small_gaps
from PyVALION.library import find_G_and_y
from PyVALION.library import find_Jason_G_and_y
from PyVALION.library import find_Jason_residuals
from PyVALION.library import find_residuals
from PyVALION.library import freq2den
from PyVALION.library import lanczos_filter
from PyVALION.library import make_empty_dict_data_jason
from PyVALION.library import mask_dict
from PyVALION.library import nearest_element
from PyVALION.library import robust_iterative_filter
from PyVALION.library import round_and_stringify
from PyVALION.library import sza_data_space
import PyVALION.plotting as pyvalion_plotting


def test_nearest_element_basic():
    """Test nearest_element basic."""
    arr = np.array([1, 3, 5, 7, 9])
    val = 6
    # 5 is closest to 6, at index 2
    assert nearest_element(arr, val) == 2


def test_nearest_element_exact_match():
    """Test nearest_element exact."""
    arr = np.array([10, 20, 30, 40])
    val = 30
    # Exact match at index 2
    assert nearest_element(arr, val) == 2


def test_nearest_element_negative_values():
    """Test nearest_element negative."""
    arr = np.array([-10, -5, 0, 5, 10])
    val = -3
    # -5 is closest to -3, at index 1
    assert nearest_element(arr, val) == 1


def test_nearest_element_float_input():
    """Test nearest_element float."""
    arr = np.array([0.1, 0.5, 0.9])
    val = 0.4
    # 0.5 is closest to 0.4
    assert nearest_element(arr, val) == 1


def test_nearest_element_empty_array():
    """Test nearest_element empty."""
    arr = np.array([])
    val = 10
    try:
        nearest_element(arr, val)
        assert False, "Expected ValueError for empty array"
    except ValueError:
        pass  # expected


def test_freq2den_scalar():
    """Test freq2den scalar."""
    freq = 1  # MHz
    expected = 1.24e10  # m^-3
    assert freq2den(freq) == expected


def test_freq2den_array():
    """Test freq2den array."""
    freq = np.array([1, 2, 3])
    expected = 1.24e10 * freq**2
    result = freq2den(freq)
    np.testing.assert_allclose(result, expected)


def test_freq2den_zero():
    """Test freq2den zero."""
    freq = 0
    expected = 0.0
    assert freq2den(freq) == expected


def test_freq2den_negative_input():
    """Test freq2den negative."""
    freq = -2
    expected = 1.24e10 * freq**2  # Should still return positive density
    assert freq2den(freq) == expected


# Test core for Jason TEC code
def test_extract_first_date_valid():
    """Test extract_first_date valid."""
    url = ("https://www.ncei.noaa.gov/thredds-ocean/dodsC/jason2/gdr/gdr/"
           + "cycle000/JA2_GPN_2PdP000_074_20080704_234513_20080705_004126.nc")
    expected = datetime.datetime(2008, 7, 4, 23, 45, 13)
    assert extract_first_date(url) == expected


def test_extract_first_date_invalid():
    """Test extract_first_date invalid."""
    url = ("https://www.ncei.noaa.gov/thredds-ocean/dodsC/jason2/gdr/gdr/"
           + "cycle000/JA2_GPN_2PdP000_074.nc")
    expected = datetime.datetime.max
    assert extract_first_date(url) == expected


def test_extract_cycle_number_valid():
    """Test extract_cycle_number valid."""
    url = ("https://www.ncei.noaa.gov/thredds-ocean/dodsC/jason2/gdr/gdr/"
           + "cycle000/JA2_GPN_2PdP000_074_20080704_234513_20080705_004126.nc")
    expected = 0
    assert extract_cycle_number(url) == expected


def test_extract_cycle_number_missing():
    """Test extract_cycle_number missing."""
    url = ("https://www.ncei.noaa.gov/thredds-ocean/dodsC/jason2/gdr/gdr/"
           + "cycleINV/JA2_GPN_2PdP000_074_20080704_234513_20080705_004126.nc")
    expected = -1
    assert extract_cycle_number(url) == expected


def test_compute_jason_tec_zero():
    """Test compute_jason_tec zero."""
    iono_ku = 0.0
    expected_tec = 0
    assert compute_jason_tec(iono_ku) == expected_tec


def test_compute_jason_tec_positive_negative():
    """Test compute_jason_tec postive and negative."""
    assert compute_jason_tec(1.0) < 0
    assert compute_jason_tec(-1.0) > 0


def test_make_empty_dict_data_jason():
    """Test make_empty_dict_data_jason zero."""
    d = make_empty_dict_data_jason()
    assert set(d.keys()) == {"dtime", "TEC", "lon", "lat", "name"}
    assert d["TEC"].size == 0


def test_concat_data_dicts_success():
    """Test concat_data_dicts success."""
    A = {"dtime": np.array([1]), "TEC": np.array([2.0]),
         "lon": np.array([3.0]), "lat": np.array([4.0]),
         "name": np.array(["JA2"])}
    B = {"dtime": np.array([5]), "TEC": np.array([6.0]),
         "lon": np.array([7.0]), "lat": np.array([8.0]),
         "name": np.array(["JA3"])}
    C = concat_data_dicts(A, B)
    assert C["TEC"].tolist() == [2.0, 6.0]


def test_concat_data_dicts_dtype_mismatch():
    """Test concat_data_dicts dtype mismatch."""
    A = {"TEC": np.array([1.0])}
    B = {"TEC": np.array([1], dtype=int)}
    try:
        concat_data_dicts(A, B)
        assert False, "Expected TypeError for mismatched types"
    except TypeError:
        pass  # expected


def test_concat_data_dicts_value_error():
    """Test concat_data_dicts value error."""
    A = {"x": np.array([1, 2, 3])}
    B = {"x": [4, 5, 6]}  # not a numpy array
    try:
        concat_data_dicts(A, B)
        assert False, "Expected ValueError because not a numpy array"
    except ValueError:
        pass  # expected


def test_compute_lanczos_kernel_properties():
    """Test compute_lanczos_kernel properties."""
    k = compute_lanczos_kernel(5, 3)
    assert np.isclose(k.sum(), 1.0)
    assert len(k) == 11


def test_lanczos_filter_nan_handling():
    """Test lanczos_filter nan handling."""
    x = np.array([1, np.nan, 3, 4, 5], dtype=float)
    y = lanczos_filter(x, 2, 3)
    assert not np.all(np.isnan(y))


def test_robust_iterative_filter_outliers():
    """Test robust_iterative_filter outlier handling."""
    data = np.array([1, 1, 1, 100, 1, 1], dtype=float)
    filtered, mask = robust_iterative_filter(data, INIT_SIGMA=2)
    assert mask[3]  # big outlier flagged


def test_apply_median_filter_preserves_nans():
    """Test apply_median_filter nan preserving."""
    data = np.array([1, np.nan, 3], dtype=float)
    result = apply_median_filter(data, 1, 1)
    assert np.isnan(result[1])


def test_round_and_stringify():
    """Test round_and_stringify success."""
    lat = np.array([12.34, -12.34])
    lon = np.array([45.67, -45.67])
    coor_str, lat_r, lon_r = round_and_stringify(lat, lon, 0.5)
    assert coor_str.shape == lat.shape
    assert np.allclose(lat_r % 0.5, 0)


def test_mask_dict():
    """Test mask_dict filters dict by boolean mask."""
    d = {"x": np.array([1, 2, 3]), "y": np.array([10, 20, 30])}
    mask = np.array([True, False, True])
    out = mask_dict(d, mask)
    assert np.all(out["x"] == np.array([1, 3]))
    assert np.all(out["y"] == np.array([10, 30]))


def test_downsample_dict():
    """Test downsample_dict success."""
    d = {"a": np.arange(10), "b": np.arange(10)}
    res = downsample_dict(d, 3)
    assert (res["a"] == [0, 3, 6, 9]).all()


def test_fill_small_gaps():
    """Test fill_small_gaps fills NaN gaps."""
    data = np.array([1.0, np.nan, 3.0])
    result = fill_small_gaps(data, 1)
    assert np.isfinite(result[1])
    assert result[0] == 1.0
    assert result[-1] == 3.0


def test_find_Jason_G_and_y_basic():
    """Test find_Jason_G_and_y builds G and y."""
    adtime = np.array([datetime.datetime(2020, 1, 1, 0, 0),
                       datetime.datetime(2020, 1, 1, 1, 0)])
    alon = np.array([0.0, 10.0])
    alat = np.array([0.0, 10.0])
    data = {
        "dtime": np.array([datetime.datetime(2020, 1, 1, 0, 30)]),
        "lat": np.array([5.0]),
        "lon": np.array([5.0]),
        "TEC": np.array([10.0]),
        "name": np.array(["JA2"])
    }
    y, units, G = find_Jason_G_and_y(adtime, alon, alat, data)
    assert "TEC" in y
    assert "TEC" in units
    assert G.ndim == 4


def test_find_Jason_residuals():
    """Test find_Jason_residuals computes residuals."""
    model = {"TEC": np.ones((1, 2, 2))}
    G = np.zeros((3, 1, 2, 2))
    obs_data = {"TEC": np.array([1.0, 2.0, 3.0])}
    units = {"TEC": "TECU"}
    _, residuals, model_units = find_Jason_residuals(model, G, obs_data, units)
    assert isinstance(residuals["TEC"], np.ndarray)
    assert model_units["TEC"] == "TECU"


def test_sza_data_space_mismatched_lengths():
    """Test sza_data_space with mismatched input lengths."""
    dtime = np.array([pd.Timestamp("2025-01-01 00:00")])
    alon = np.array([0, 10])
    alat = np.array([45, 55])
    try:
        sza_data_space(dtime, alon, alat)
        assert False, "Expected ValueError due to mismatched input lengths"
    except ValueError:
        assert True


def test_sza_data_space_known_results():
    """Test sza_data_space with known valid inputs."""
    dtime = np.reshape(np.array([datetime.datetime(2023, 11, 7, 21, 0, 0),
                                 datetime.datetime(2023, 11, 7, 21, 15, 0)]),
                       (1, 2))
    alon = np.reshape(np.array([166.65, -83.56]), (1, 2))
    alat = np.reshape(np.array([19.29, 45.07]), (1, 2))
    result = sza_data_space(dtime, alon, alat)

    expected = np.array([[64.17772638, 81.58068788]])
    assert np.allclose(result, expected, atol=1e-6), (
        f"Expected {expected}, got {result}")


def test_bilinear_weights_regular_case():
    """Test bilinear weights for a typical interior grid point."""
    alat = np.array([0.0, 1.0, 2.0])
    alon = np.array([10.0, 11.0, 12.0])

    ob_lat = 0.25
    ob_lon = 10.75

    weights, i_lat, i_lon = bilinear_weights(alat, alon, ob_lat, ob_lon)

    # Check indices correspond to surrounding cell
    assert np.array_equal(i_lat, np.array([0, 0, 1, 1]))
    assert np.array_equal(i_lon, np.array([0, 1, 0, 1]))

    # Check weights sum to 1
    assert_allclose(weights.sum(), 1.0)

    # Verify bilinear interpolation result
    grid = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    interp = np.sum(weights * grid.flatten())

    # Manual bilinear computation
    t = 0.25
    u = 0.75
    expected = (
        (1 - t) * (1 - u) * 1.0
        + (1 - t) * u * 2.0
        + t * (1 - u) * 3.0
        + t * u * 4.0
    )

    assert_allclose(interp, expected)


def test_weights_sum_to_one():
    """Ensure weights always sum to one."""
    alat = np.array([0.0, 1.0])
    alon = np.array([10.0, 11.0])

    weights, _, _ = bilinear_weights(alat, alon, 0.4, 10.6)

    assert_allclose(weights.sum(), 1.0)


def test_observation_on_grid_point():
    """If observation lies exactly on a grid node."""
    alat = np.array([0.0, 1.0, 2.0])
    alon = np.array([10.0, 11.0, 12.0])

    ob_lat = 1.0
    ob_lon = 11.0

    weights, i_lat, i_lon = bilinear_weights(alat, alon, ob_lat, ob_lon)

    # Grid point should receive full weight
    assert_allclose(weights, np.array([0.0, 0.0, 0.0, 1.0]))

    # Indices should correspond to surrounding cell
    assert np.array_equal(i_lat, np.array([0, 0, 1, 1]))
    assert np.array_equal(i_lon, np.array([0, 1, 0, 1]))


def test_observation_on_lat_grid_line():
    """Observation exactly on a latitude grid line."""
    alat = np.array([0.0, 1.0, 2.0])
    alon = np.array([10.0, 11.0])

    ob_lat = 1.0
    ob_lon = 10.5

    weights, _, _ = bilinear_weights(alat, alon, ob_lat, ob_lon)

    # Only upper latitude row should contribute
    assert_allclose(weights[0], 0.0)
    assert_allclose(weights[1], 0.0)

    assert_allclose(weights.sum(), 1.0)


def test_observation_on_lon_grid_line():
    """Observation exactly on a longitude grid line."""
    alat = np.array([0.0, 1.0])
    alon = np.array([10.0, 11.0, 12.0])

    ob_lat = 0.5
    ob_lon = 11.0

    weights, _, _ = bilinear_weights(alat, alon, ob_lat, ob_lon)

    # Only right column should contribute
    assert_allclose(weights[0], 0.0)
    assert_allclose(weights[2], 0.0)

    assert_allclose(weights.sum(), 1.0)


def test_find_G_and_y_and_find_residuals_keys():
    """Verify find_G_and_y and find_residuals match documented dict keys."""
    adtime = np.array([datetime.datetime(2024, 7, 1, 0, 0),
                       datetime.datetime(2024, 7, 1, 0, 15)])
    alon = np.array([-120.0, -110.0])
    alat = np.array([40.0, 50.0])
    data = {
        "dtime": np.array([datetime.datetime(2024, 7, 1, 0, 2)]),
        "fof2": np.array([5.0]),
        "hmf2": np.array([300.0]),
        "B0": np.array([100.0]),
        "B1": np.array([2.0]),
        "lon": np.array([247.32]),
        "lat": np.array([43.81]),
        "name": np.array(["AC843"]),
    }

    y, units, G, ion_info = find_G_and_y(
        adtime, alon, alat, data, save_dir="", name_run="",
        interp_method="bilinear", pickle_outputs=False
    )

    assert set(y.keys()) == {
        "fof2", "NmF2", "hmF2", "B0", "B1", "lon", "lat", "time", "name"
    }
    assert set(ion_info.keys()) == {"name", "lon", "lat"}
    assert G.shape == (1, 2, 2, 2)

    model = {"hmF2": np.full((2, 2, 2), 290.0)}
    model_data, residuals, model_units, res_ion = find_residuals(
        model, G, y, ion_info, units
    )
    assert_allclose(model_data["hmF2"], np.array([290.0]))
    assert_allclose(residuals["hmF2"], np.array([10.0]))
    assert_allclose(res_ion["hmF2"], np.array([10.0]))
    assert model_units["hmF2"] == "km"


def test_docstrings_rst_formatting():
    """Verify public docstrings avoid RST indentation and section defects."""
    section_re = re.compile(r"^(Parameters|Returns|Raises|Notes|See Also):$")
    nested_def_re = re.compile(r"^\s{4,}[A-Za-z_][A-Za-z0-9_]*\s*:\s*\S+")
    bare_role_re = re.compile(r"(?<!:)class:`")

    for mod in (pyvalion_library, pyvalion_plotting):
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__ != mod.__name__:
                continue
            doc = inspect.getdoc(obj)
            assert doc, f"Missing docstring for {mod.__name__}.{name}"
            assert not bare_role_re.search(doc), (
                f"Malformed :class: role in {mod.__name__}.{name}"
            )
            lines = doc.splitlines()
            for idx, line in enumerate(lines):
                stripped = line.strip()
                assert not section_re.match(stripped), (
                    f"Trailing colon in section header '{stripped}' "
                    f"in {mod.__name__}.{name}"
                )
                if idx > 0 and stripped and set(stripped) == {"-"}:
                    header = lines[idx - 1].strip()
                    assert len(stripped) == len(header), (
                        f"Underline length mismatch for '{header}' "
                        f"in {mod.__name__}.{name}"
                    )
                if idx > 0 and idx + 1 < len(lines):
                    cur_indent = len(line) - len(line.lstrip())
                    prev = lines[idx - 1]
                    nxt = lines[idx + 1]
                    nxt_indent = len(nxt) - len(nxt.lstrip())
                    if (nested_def_re.match(line)
                            and nxt.strip()
                            and nxt_indent > cur_indent
                            and prev.strip()
                            and not nested_def_re.match(prev)):
                        prev_indent = len(prev) - len(prev.lstrip())
                        assert prev_indent != cur_indent, (
                            f"Missing blank line before nested definition "
                            f"'{stripped}' in {mod.__name__}.{name}"
                        )


def test_docstrings_numpydoc_and_docutils_clean():
    """Verify public docstrings parse with zero numpydoc/docutils warnings."""
    docutils_core = pytest.importorskip("docutils.core")
    docscrape = pytest.importorskip("numpydoc.docscrape")

    for mod in (pyvalion_library, pyvalion_plotting):
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__ != mod.__name__:
                continue
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                parsed = docscrape.FunctionDoc(obj)
            assert not caught, (
                f"numpydoc warnings in {mod.__name__}.{name}: "
                f"{[str(w.message) for w in caught]}"
            )
            for section in ("Parameters", "Returns", "Raises"):
                for item in parsed[section]:
                    desc = "\n".join(item.desc)
                    if not desc.strip():
                        continue
                    err_stream = io.StringIO()
                    docutils_core.publish_parts(
                        source=desc,
                        writer_name="html",
                        settings_overrides={
                            "warning_stream": err_stream,
                            "report_level": 2,
                        },
                    )
                    err_output = err_stream.getvalue().strip()
                    assert not err_output, (
                        f"docutils error in {mod.__name__}.{name} "
                        f"({section}/{item.name}): {err_output}"
                    )
