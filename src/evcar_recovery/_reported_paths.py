"""Output protection shared by the reported-analysis entry points."""
from pathlib import Path


def guard_output(output,input_root=None):
    output=Path(output).expanduser().resolve()
    package=Path(__file__).resolve().parent
    distribution=package.parent.parent if package.parent.name=="src" else package.parent
    for protected in (package,distribution):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Keep analysis outputs outside the software tree and its containing directories.")
    if input_root is not None:
        inputs=Path(input_root).expanduser().resolve()
        if output.is_relative_to(inputs) or inputs.is_relative_to(output):
            raise ValueError("Keep analysis outputs separate from the supplied input tree.")
    return output
