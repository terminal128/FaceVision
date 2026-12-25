"""Сборка архивов по списку файлов, без базы и личных данных."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

release = Path("release")
release.mkdir(exist_ok=True)
with ZipFile(release/"FaceVision_Portable.zip","w",ZIP_DEFLATED,compresslevel=5) as archive:
    for path in Path("dist/FaceVision").rglob("*"):
        if path.is_file() and "data" not in path.relative_to("dist/FaceVision").parts[:1]:
            archive.write(path,path.relative_to("dist"))
    archive.writestr("FaceVision/portable.flag","Keep user data next to the executable.")
with ZipFile(release/"FaceVision_Source.zip","w",ZIP_DEFLATED) as archive:
    for item in ["*.py", "*.iss", "requirements.txt", "README.txt", "build.ps1",
                 "tests/*.py", "assets/*", "tools/convert.py"]:
        for path in Path().glob(item):
            if path.is_file():
                archive.write(path,Path("FaceVision")/path)
