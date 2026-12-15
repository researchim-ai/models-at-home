"""Atomic registration shared by the reward and policy developer tools."""
import keyword
from pathlib import Path
import re
import tempfile


def validate_extension(name, label, reserved):
    if (not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', name) or keyword.iskeyword(name)
            or name == 'drgrpo' or re.fullmatch(r'con|prn|aux|nul|com[1-9]|lpt[1-9]', name)):
        raise ValueError('Use a portable lowercase Python identifier, e.g. clipped_centered')
    if name in reserved:
        raise ValueError(f'ID already registered: {name}')
    if not label.strip() or not label.isprintable() or len(label) > 100:
        raise ValueError('Provide a printable display label of 1–100 characters')


def publish(root, manifest, name, files):
    # Publish the allowlist last. A failed operation can only remove its own new files.
    lock = manifest.with_name('.scaffold.lock')
    lock.touch(exist_ok=False)
    try:
        created = []
        temp = None
        try:
            original = manifest.read_text(encoding='utf-8')
            marker = '\n)\n\nMODULES = '
            if original.count(marker) != 1 or f"    '{name}'," in original:
                raise ValueError('Unexpected or changed extension manifest. Inspect ENABLED.')
            updated = original.replace(marker, f"\n    '{name}'," + marker)
            compile(updated, str(manifest), 'exec')
            for path, content in files.items():
                compile(content, str(path), 'exec')
                with path.open('x', encoding='utf-8') as stream:
                    created.append(path)
                    stream.write(content)
            with tempfile.NamedTemporaryFile('w', dir=manifest.parent, encoding='utf-8', delete=False) as out:
                temp = Path(out.name)
                out.write(updated)
            temp.chmod(manifest.stat().st_mode)
            if manifest.read_text(encoding='utf-8') != original:
                raise ValueError('Manifest changed during generation. Retry.')
            temp.replace(manifest)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        finally:
            if temp:
                temp.unlink(missing_ok=True)
    finally:
        lock.unlink(missing_ok=True)
    return [str(path.relative_to(root)) for path in (*files, manifest)]
