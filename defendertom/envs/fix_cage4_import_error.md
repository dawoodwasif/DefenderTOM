# Fixing the CAGE-4 / CybORG Import Error

## Problem

After installing CAGE-4, Python may still fail with:

```text
ModuleNotFoundError: No module named 'CybORG'
```

This can happen even if `pip install` says `Successfully installed CybORG-4.0`.

The usual cause is that the CAGE-4 source folder is not on Python's import path.

---

## 1. Clone CAGE-4 inside your project or research folder

```powershell
git clone https://github.com/cage-challenge/cage-challenge-4.git
cd cage-challenge-4
pip install -e .
```

Then test inside the cloned folder:

```powershell
python -c "import CybORG; print(CybORG.__file__); from CybORG import CybORG; print(CybORG)"
```

If this works only inside `cage-challenge-4` but fails from your main project folder, continue below.

---

## 2. Find the real site-packages folder

Run this from your active conda environment:

```powershell
python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
```

Example output:

```text
C:\Users\dawoo\miniconda3\envs\defendertom\Lib\site-packages
```

---

## 3. Add CAGE-4 to Python's search path

Run this command, replacing the path if your CAGE-4 folder is somewhere else:

```powershell
python -c "import sysconfig, pathlib; site = pathlib.Path(sysconfig.get_paths()['purelib']); p = site / 'cage_challenge_4_source.pth'; p.write_text(r'G:\Research\DefenderTOM\defendertom_code\cage-challenge-4' + '\n'); print('written:', p)"
```

This creates a `.pth` file inside `site-packages` so Python can always find the local CAGE-4 source.

---

## 4. Test from your main project folder

Go back to your project root:

```powershell
cd G:\Research\DefenderTOM\defendertom_code
```

Then run:

```powershell
python -c "import CybORG; print(CybORG.__file__); from CybORG import CybORG; print(CybORG)"
```

Expected output should include something like:

```text
G:\Research\DefenderTOM\defendertom_code\cage-challenge-4\CybORG\__init__.py
<class 'CybORG.env.CybORG'>
```

---

## 5. Run your test again

```powershell
python .\test_cage.py
```

---

## Notes

- The Gym and pygame warnings are usually not the main issue.
- If `import CybORG` works, the import/path problem is solved.
- Any later error about `ScenarioGenerator`, `blue_agent_0`, or action objects is a separate CybORG API wiring issue, not an import issue.
