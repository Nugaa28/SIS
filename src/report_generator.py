
import json
import pandas as pd

from pathlib import Path
from datetime import datetime


def prepare_output_directory():
    """
    Create report output directories.
    """

    base_dir = Path(__file__).resolve().parent.parent

    output_dir = base_dir / "reports"

    output_dir.mkdir(exist_ok=True)

    (output_dir / "tables").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    return output_dir


def save_json_report(
    report_data,
    filename="sis_assessment.json"
):
    """
    Save investigation results as JSON.
    """

    output_dir = prepare_output_directory()

    output_path = output_dir / filename

    report_data["generated_at"] = (
        datetime.now().isoformat(timespec="seconds")
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report_data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(f"JSON report saved: {output_path}")

    return output_path


def save_text_report(
    report_data,
    filename="sis_assessment.txt"
):
    """
    Generate readable text assessment report.
    """

    output_dir = prepare_output_directory()

    output_path = output_dir / filename

    lines = []

    lines.append("=" * 60)
    lines.append("       SIS DATASET INVESTIGATION REPORT")
    lines.append("=" * 60)

    lines.append(
        f"Generated at: {datetime.now()}"
    )

    lines.append("")

    for section, content in report_data.items():

        lines.append("-" * 60)
        lines.append(section.upper().replace("_", " "))
        lines.append("-" * 60)

        if isinstance(content, dict):

            for key, value in content.items():

                lines.append(
                    f"{key}: {value}"
                )

        elif isinstance(content, list):

            for item in content:
                lines.append(f"- {item}")

        else:

            lines.append(str(content))

        lines.append("")

    lines.append("=" * 60)
    lines.append("END OF SIS INVESTIGATION REPORT")
    lines.append("=" * 60)

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print(f"Text report saved: {output_path}")

    return output_path


def save_analysis_table(
    dataframe,
    filename="analysis_results.csv"
):
    """
    Save analysis results as CSV.
    """

    output_dir = prepare_output_directory()

    output_path = (
        output_dir / "tables" / filename
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"CSV report saved: {output_path}")

    return output_path
