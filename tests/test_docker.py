"""The Docker image must contain every file the web app needs: it copies files one by one, so a new module is easy to forget."""
import ast
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def local_modules(start="app", found=None):
    """Names of the .py files in the repository root that `start` imports, directly or through each other."""
    found = {start} if found is None else found
    with open(os.path.join(ROOT, start + ".py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top not in found and os.path.exists(os.path.join(ROOT, top + ".py")):
                found.add(top)
                local_modules(top, found)
    return found


def copied_by_dockerfile():
    with open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8") as f:
        copies = [line.split()[1:-1] for line in f if re.match(r"\s*COPY\s", line)]
    return {item for items in copies for item in items}


def test_the_app_imports_the_modules_this_test_expects():
    assert {"app", "batch", "applicability", "dti_mlp", "uncertainty"} <= local_modules()


def test_every_module_the_app_imports_is_copied_into_the_image():
    copied = copied_by_dockerfile()
    missing = sorted(m + ".py" for m in local_modules() if m + ".py" not in copied)
    assert not missing, "Dockerfile does not COPY %s" % ", ".join(missing)


def test_the_image_gets_the_page_the_style_and_the_model_files():
    assert {"templates/", "static/", "DTI_MLP/"} <= copied_by_dockerfile()
    for name in ("model.pt.part00", "applicability.npz", "applicability.json"):
        assert os.path.exists(os.path.join(ROOT, "DTI_MLP", name))
