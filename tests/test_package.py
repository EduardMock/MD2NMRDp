"""The package imports in the target environment, where the 2023 modules cannot be imported."""
import md2nmrdp


def test_import_does_not_need_the_2023_modules():
    assert isinstance(md2nmrdp.__version__, str)
