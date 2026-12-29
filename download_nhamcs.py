
import os
import urllib.request
import zipfile

BASE_URL = (
    "https://ftp.cdc.gov/pub/health_statistics/"
    "NCHS/Dataset_Documentation/NHAMCS/stata/"
)

OUTPUT_DIR = "nhamcs_data"

FILES = [
    "ed2014-stata.zip",
    "ED2015-stata.zip",
    "ED2016-stata.zip",
    "ed2017-stata.zip",
    "ED2018-stata.zip",
    "ED2019-stata.zip",
    "ed2020-stata.zip",
    "ed2021-stata.zip",
    "ed2022-stata.zip",
]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_files = 0

    for filename in FILES:
        url = BASE_URL + filename
        zip_path = os.path.join(OUTPUT_DIR, filename)

        print(f"\nDownloading {filename}...")

        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"}
            )

            with urllib.request.urlopen(request) as response:
                with open(zip_path, "wb") as output:
                    output.write(response.read())

            print("Download complete. Extracting...")

            with zipfile.ZipFile(zip_path, "r") as archive:

                dta_files = [
                    name for name in archive.namelist()
                    if name.lower().endswith(".dta")
                    and not name.endswith("/")
                ]

                if not dta_files:
                    raise RuntimeError(
                        f"No .dta files found in {filename}"
                    )

                for member in dta_files:
                    destination_name = os.path.basename(member)
                    destination = os.path.join(
                        OUTPUT_DIR, destination_name
                    )

                    if os.path.exists(destination):
                        raise RuntimeError(
                            f"Duplicate file: {destination_name}"
                        )

                    with archive.open(member) as source:
                        with open(destination, "wb") as target:
                            target.write(source.read())

                    total_files += 1
                    print(f"Extracted: {destination_name}")

            os.remove(zip_path)
            print("Completed successfully.")

        except Exception as error:
            print(f"ERROR downloading {filename}: {error}")
            raise

    print("\n================================")
    print("ALL DATASETS DOWNLOADED!")
    print(f"Total .dta files: {total_files}")
    print(f"Location: {os.path.abspath(OUTPUT_DIR)}")
    print("================================")


if __name__ == "__main__":
    main()
