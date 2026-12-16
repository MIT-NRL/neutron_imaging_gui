"""Portable scientific settings and ordered source manifest. No executable job settings."""
from concurrent.futures import CancelledError
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import os

from qtpy import QtWidgets

_KEYS = ("projection_files","white_files","dark_files")


def manifest(recipe, progress, cancel):
    paths = [Path(p).resolve() for key in _KEYS for p in recipe["input"][key]]
    root = Path(os.path.commonpath([p.parent for p in paths]))
    entries = []
    for number, path in enumerate(paths):
        digest = sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4*1024**2):
                if cancel.is_set():
                    raise CancelledError()
                digest.update(chunk)
        entries.append([str(path.relative_to(root)), digest.hexdigest()])
        progress((number+1)/len(paths), f"Verifying {path.name}")
    return str(root), entries


def verify(bundle, directory, execution, output, progress, cancel):
    from neutron_imaging_tools.workflow import validate_recipe
    if bundle.get("version") != 1:
        raise ValueError("Unsupported trial format.")
    recipe = deepcopy(bundle["recipe"])
    directory = Path(directory).resolve()
    entries = iter(bundle["sources"])
    for key in _KEYS:
        paths = []
        for original in recipe["input"][key]:
            relative, _ = next(entries)
            path = (directory/relative).resolve()
            if not path.is_relative_to(directory) or path.name != Path(original).name:
                raise ValueError("Source order or path does not match the transfer manifest.")
            paths.append(str(path))
        recipe["input"][key] = paths
    recipe["execution"] = execution
    recipe["output"]["directory"] = output
    recipe = validate_recipe(recipe)
    if manifest(recipe,progress,cancel)[1] != bundle["sources"]:
        raise ValueError("Source identity check failed. Check the selected data root.")
    return recipe


def export_trial(w):
    try:
        recipe = w._recipe(snapshot_only=True)
    except ValueError as exc:
        w.log(str(exc))
        return
    path, _ = QtWidgets.QFileDialog.getSaveFileName(w,"Export portable trial","trial.json","JSON (*.json)")
    if not path:
        return
    bundle = dict(version=1, recipe=recipe, scope=w.processing_resources.request(),
                  regions=deepcopy(w.session["display"].get("region_analysis_v1",{})))
    def write(progress, cancel):
        bundle["root"], bundle["sources"] = manifest(recipe,progress,cancel)
        if Path(path).resolve() in [Path(p).resolve() for k in _KEYS for p in recipe["input"][k]]:
            raise ValueError("Choose an output separate from source images.")
        bundle["recipe"].pop("execution",None)
        Path(path).write_text(json.dumps(bundle,allow_nan=False,indent=2), encoding="utf8")
        return f"Portable trial saved · {path}"
    w._start_operation("Indexing source TIFFs…",write,w.log)


def import_trial(w):
    from .workspace_model import default_session
    from .workspace import STAGES
    path, _ = QtWidgets.QFileDialog.getOpenFileName(w,"Import portable trial","","JSON (*.json)")
    if not path:
        return
    try:
        bundle = json.loads(Path(path).read_text(encoding="utf8"))
        scope, index, start, stop = bundle["scope"]
        choice = w.processing_resources.scope.findText(scope)
        if choice < 0 or not all(type(n) is int and n>=0 for n in (index,start,stop)):
            raise ValueError("Invalid trial scope.")
        root = bundle["root"]
    except (ValueError, TypeError, KeyError, OSError) as exc:
        w.log(str(exc))
        return
    directory = QtWidgets.QFileDialog.getExistingDirectory(w,f"Map source root · {root}")
    if not directory:
        return
    output = str(Path(w.output_edit.text()).resolve()/"imported-trial")
    execution = w._resources()
    def apply(recipe):
        text = (f"{root}\n→ {directory}\nOrdered sources verified · {scope} · Local RAM\n"
                f"Production output: {output}\nOpen as a new workspace?")
        if QtWidgets.QMessageBox.question(w,"Verified trial",text) != QtWidgets.QMessageBox.Yes or not w._confirm_discard():
            return
        session = default_session()
        session.update(stages={mode:"Dataset" for mode in STAGES}, processing_resources=[1,0,0,choice,start,stop])
        session["display"]["region_analysis_v1"] = bundle.get("regions",{})
        w._replace_session(session,demo=False)
        w._restore_scientific_recipe(recipe)
        w.output_edit.setText(output)
        w.set_stage("Prepare","Tomography")
        w.prepare_review.frames.index.setValue(index)
        w.mark_dirty()
        w.log("Verified trial loaded in RAM. Select Disk cache and Full scan explicitly for production.")
    w._start_operation("Checking ordered sources…",lambda p,c:verify(bundle,directory,execution,output,p,c),apply)
