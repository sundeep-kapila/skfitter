# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""A DFT run given as one zip file ([dft] archive = "run.zip", and the same in [dft.extra]).

The files are found by their role, not by an exact name: Quantum ESPRESSO's own names (qe_bands.xml, qe_scf.out, ...),
the same with a run's seed in front (PRAYOGA's downloads: <seed>_qe_bands.xml), pw.x's data-file-schema.xml, and for
VASP vasprun.xml / KPOINTS. A zip inside the zip (PRAYOGA's <seed>_qe_run.zip, which holds the raw bands.x spin files)
is searched as well; a file at the top level wins over one in an inner zip. Two candidates for one role at the same
level are an error that names them (give the member in the configuration: xml = "name/in/the/zip").

Only the files that are needed are read, each written under its role's name into a cache folder named after the zip's
checksum (<output>/.dft_archive/<sha1>/), so a second run reads nothing again; nothing in the zip chooses where a file
is written. The resolved paths are what the rest of SKFitter sees, as if the files had been given one by one.

    files = resolve(zip_path, "espresso", cache_root, need=("xml",), want=("bands_in", "scf", "projwfc"),
                    spin=True, explicit={})
    files["xml"], files.get("spin")            # paths; spin = the bands.x energies file (its .1 .2 .3 sit next to it)
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import zipfile

# role -> file name patterns (lower case, matched against a member's base name), most specific first
PATTERNS = {
    "espresso": {
        "xml": ("qe_bands.xml", "*_qe_bands.xml", "data-file-schema.xml"),
        "bands_in": ("qe_bands.in", "*_qe_bands.in"),
        "scf": ("qe_scf.out", "*_qe_scf.out"),
        "projwfc": ("qe_projwfc_up", "*_qe_projwfc_up", "qe_projwfc_up.gz", "*_qe_projwfc_up.gz", "*.projwfc_up"),
        "projwfc_down": ("qe_projwfc_down", "*_qe_projwfc_down", "qe_projwfc_down.gz", "*_qe_projwfc_down.gz",
                         "*.projwfc_down"),
        "spin": ("qe_spin", "*_qe_spin"),
    },
    "vasp": {
        "vasprun": ("vasprun.xml", "*_vasprun.xml", "*vasprun*.xml"),
        "kpoints": ("kpoints", "*_kpoints", "kpoints_opt"),
    },
}
SPIN_PARTS = (".1", ".2", ".3")                  # bands.x lsigma files next to the energies file: sigma_x, y, z
SKIP_INNER = ("*density*.zip", "*failed*.zip")   # inner zips that never hold the files (charge density, failed runs)
CACHE = ".dft_archive"
CHUNK = 1 << 20


class ArchiveError(ValueError):
    """The zip lacks a needed file, has two candidates for one, or cannot be read."""


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _base(name: str) -> str:
    return name.rstrip("/").rsplit("/", 1)[-1]


class _Tree:
    """The members of a zip and of the zips inside it: [(depth, inner zip name or None, member name)]."""

    def __init__(self, path: str, scratch: str):
        self.path, self.scratch = path, scratch
        self.members = []
        self.inner = {}                            # inner zip member -> its extracted path
        try:
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    if info.is_dir():
                        continue
                    self.members.append((0, None, info.filename))
                    low = _base(info.filename).lower()
                    if low.endswith(".zip") and not any(fnmatch.fnmatch(low, p) for p in SKIP_INNER):
                        dst = os.path.join(scratch, "inner_" + hashlib.sha1(info.filename.encode()).hexdigest()[:12]
                                           + ".zip")
                        if not os.path.isfile(dst) or os.path.getsize(dst) != info.file_size:
                            with z.open(info) as src, open(dst + ".part", "wb") as out:
                                shutil.copyfileobj(src, out, CHUNK)
                            os.replace(dst + ".part", dst)
                        self.inner[info.filename] = dst
            for name, p in self.inner.items():
                with zipfile.ZipFile(p) as z:
                    self.members += [(1, name, i.filename) for i in z.infolist() if not i.is_dir()]
        except zipfile.BadZipFile as exc:
            raise ArchiveError(f"{os.path.basename(path)} is not a readable zip file ({exc})") from exc

    def listing(self, limit: int = 30) -> str:
        names = [(m if inner is None else f"{inner}/{m}") for _, inner, m in self.members]
        more = f", ... ({len(names) - limit} more)" if len(names) > limit else ""
        return ", ".join(names[:limit]) + more if names else "nothing"

    def find(self, role: str, patterns) -> list:
        """The candidates for a role: those at the shallowest level that has any, and among them those matching the
        most specific pattern: [(depth, inner, member)]."""
        ranked = []
        for m in self.members:
            low = _base(m[2]).lower()
            idx = next((i for i, pat in enumerate(patterns) if fnmatch.fnmatch(low, pat)), None)
            if idx is not None:
                ranked.append(((m[0], idx), m))
        if not ranked:
            return []
        best = min(r for r, _ in ranked)
        return [m for r, m in ranked if r == best]

    def named(self, name: str) -> list:
        """Members called `name` (a full member path, or a base name; inner zips as 'inner.zip/member')."""
        out = []
        for m in self.members:
            full = m[2] if m[1] is None else f"{m[1]}/{m[2]}"
            if name in (full, m[2]) or name == _base(m[2]):
                out.append(m)
        return out

    def sibling(self, member, suffix: str):
        depth, inner, name = member
        want = name + suffix
        return next((m for m in self.members if m[1] == inner and m[2] == want), None)

    def extract(self, member, dst: str) -> str:
        depth, inner, name = member
        src_zip = self.path if inner is None else self.inner[inner]
        with zipfile.ZipFile(src_zip) as z:
            info = z.getinfo(name)
            if os.path.isfile(dst) and os.path.getsize(dst) == info.file_size:
                return dst                          # unpacked by an earlier run (the folder is the zip's checksum)
            with z.open(info) as src, open(dst + ".part", "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
        os.replace(dst + ".part", dst)
        return dst


def _projwfc_twin(archive: str, explicit: dict) -> dict:
    """A named spin-up projwfc file (*_up) brings its spin-down twin (*_down) when the archive has one; a
    non-collinear run's projwfc is named *_up alone and stays so."""
    pw = str(explicit.get("projwfc") or "")
    if not pw.endswith("_up") or "projwfc_down" in explicit:
        return explicit
    twin = pw[:-3] + "_down"
    try:
        with zipfile.ZipFile(archive) as z:
            if twin in z.namelist():
                return dict(explicit, projwfc_down=twin)
    except (zipfile.BadZipFile, OSError):
        pass
    return explicit


def resolve(archive: str, code: str, cache_root: str, *, need=(), want=(), spin: bool = False,
            explicit=None, label: str = "[dft]") -> dict:
    """{role: path} of the files of `archive` for `code` ('espresso' or 'vasp'), unpacked into the cache. need: roles
    that must be found (ArchiveError otherwise); want: roles used when present; spin: the bands.x spin files are needed
    (espresso: the energies file 'spin', with its .1 .2 .3); explicit: {role: member name} chosen by the user.
    Also returns '_archive' (the zip), '_members' {role: member as written in the zip} for the run's record."""
    if code not in PATTERNS:
        raise ArchiveError(f"{label} archive: code must be 'espresso' or 'vasp'")
    if not os.path.isfile(archive):
        raise ArchiveError(f"{label} archive: file not found: {archive}")
    explicit = dict(explicit or {})
    explicit = _projwfc_twin(archive, explicit)
    digest = _sha1(archive)
    folder = os.path.join(cache_root, CACHE, digest[:16])
    os.makedirs(folder, exist_ok=True)
    tree = _Tree(archive, folder)
    zname = os.path.basename(archive)
    roles = list(dict.fromkeys(list(need) + list(want) + list(explicit) + (["spin"] if spin and code == "espresso"
                                                                           else [])))
    if code == "espresso" and "projwfc" in roles:
        roles.append("projwfc_down")
    out = {"_archive": os.path.abspath(archive), "_members": {}}
    missing = []
    for role in roles:
        if role not in PATTERNS[code]:
            raise ArchiveError(f"{label}: {role!r} cannot be taken from an archive for code {code!r}")
        if role in explicit:
            hits = tree.named(str(explicit[role]))
            if not hits:
                raise ArchiveError(f"{label} {role} = {explicit[role]!r}: no such file in {zname} (it holds: "
                                   f"{tree.listing()})")
        else:
            hits = tree.find(role, PATTERNS[code][role])
        if not hits:
            if role in need or (role == "spin" and spin):
                missing.append(role)
            continue
        if len(hits) > 1:
            names = ", ".join(m[2] if m[1] is None else f"{m[1]}/{m[2]}" for m in hits)
            raise ArchiveError(f"{label}: {zname} has more than one candidate for {role} ({names}); name one in the "
                               f"configuration, e.g. {role} = \"{hits[0][2]}\"")
        m = hits[0]
        base = _base(m[2])
        name = role + (".gz" if base.lower().endswith(".gz") else "")
        if role == "xml":
            name = "qe_bands.xml"
        elif role == "projwfc":
            name = "qe_projwfc_up" + (".gz" if base.lower().endswith(".gz") else "")
        elif role == "projwfc_down":
            name = "qe_projwfc_down" + (".gz" if base.lower().endswith(".gz") else "")
        elif role in ("vasprun", "kpoints"):
            name = {"vasprun": "vasprun.xml", "kpoints": "KPOINTS"}[role]
        elif role in ("bands_in", "scf"):
            name = {"bands_in": "qe_bands.in", "scf": "qe_scf.out"}[role]
        elif role == "spin":
            name = "qe_spin"
            parts = [tree.sibling(m, s) for s in SPIN_PARTS]
            if any(p is None for p in parts):
                lacking = [os.path.basename(m[2]) + s for s, p in zip(SPIN_PARTS, parts) if p is None]
                raise ArchiveError(f"{label}: spin texture requested, but {zname} has {m[2]} without "
                                   f"{', '.join(lacking)} (bands.x with lsigma writes all three)")
            for s, p in zip(SPIN_PARTS, parts):
                tree.extract(p, os.path.join(folder, name + s))
        out[role] = tree.extract(m, os.path.join(folder, name))
        out["_members"][role] = m[2] if m[1] is None else f"{m[1]}/{m[2]}"
    if missing:
        what = {"xml": "the pw.x XML of the bands run (qe_bands.xml)", "vasprun": "vasprun.xml",
                "kpoints": "KPOINTS", "spin": "the bands.x spin files (qe_spin, qe_spin.1, .2, .3)"}
        raise ArchiveError(f"{label}: {zname} lacks " + "; ".join(what.get(r, r) for r in missing)
                           + f" (it holds: {tree.listing()})")
    return out


def kpoints_from_vasprun(vasprun: str, out_path: str) -> str:
    """A line-mode KPOINTS file for a band run whose own KPOINTS is not at hand, rebuilt from vasprun.xml: the number
    of points per segment (<generation> divisions) and each segment's first and last k-point from the k-point list.
    Γ is labelled; other corners get K1, K2, ... (the same point the same label). Returns out_path."""
    import xml.etree.ElementTree as ET
    div, kpts = None, []
    for _, el in ET.iterparse(vasprun, events=("end",)):
        if el.tag == "generation":
            if (el.get("param") or "").lower() != "listgenerated":
                raise ArchiveError(f"{os.path.basename(vasprun)} is not a line-mode band run (no KPOINTS can be "
                                   "rebuilt): give its KPOINTS file")
            d = el.find("i[@name='divisions']")
            div = int(d.text) if d is not None else None
        elif el.tag == "varray" and el.get("name") == "kpointlist":
            kpts = [[float(x) for x in v.text.split()] for v in el.findall("v")]
            break
    if not div or not kpts or len(kpts) % div:
        raise ArchiveError(f"{os.path.basename(vasprun)}: cannot rebuild the k-path ({len(kpts)} k-points, "
                           f"{div} per segment): give its KPOINTS file")
    labels = {}

    def label(k):
        key = tuple(round(c, 4) + 0.0 for c in k)
        if all(abs(c) < 1e-6 for c in key):
            return "Γ"
        return labels.setdefault(key, f"K{len(labels) + 1}")
    lines = ["KPOINTS rebuilt from vasprun.xml by SKFitter (corner labels are not the run's)", f"{div}", "Line-mode",
             "Reciprocal"]
    for s in range(len(kpts) // div):
        for k in (kpts[s * div], kpts[s * div + div - 1]):
            lines.append("  " + "  ".join(f"{c:12.8f}" for c in k) + f"  {label(k)}")
        lines.append("")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_path
