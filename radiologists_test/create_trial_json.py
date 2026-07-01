import os
import json

#SCRIPT HAS TO BE RUN FROM THE 'radiologists_test' FOLDER!

# Constant for the trial_images base path (can be absolute or relative)
TRIAL_IMAGES_PATH = "trial_images"  # change this if needed

QUESTION_TITLE = "Choose the best cast removal."


def build_survey_json(trial_images_path: str) -> dict:
    # Get all trial directories inside trial_images (e.g., trial1, trial2, ...)
    trials = sorted(
        d for d in os.listdir(trial_images_path)
        if os.path.isdir(os.path.join(trial_images_path, d))
    )

    pages = []

    for trial_name in trials:
        trial_dir = os.path.join(trial_images_path, trial_name)

        # Reference image: reference_image.png
        reference_image_filename = "reference_image.png"
        reference_image_path = os.path.join(trial_dir, reference_image_filename)

        if not os.path.exists(reference_image_path):
            # Skip folders without the reference image
            continue

        # Choices: all choice*.png files
        choice_files = sorted(
            f for f in os.listdir(trial_dir)
            if f.startswith("choice") and f.endswith(".png")
        )

        choices = []
        for choice_file in choice_files:
            # choice file like "choice1.png" -> value: "choice1"
            value = os.path.splitext(choice_file)[0]
            image_link = f"{TRIAL_IMAGES_PATH}/{trial_name}/{choice_file}"
            choices.append({
                "value": value,
                "imageLink": image_link,
            })

        if not choices:
            # Skip trials with no choices
            continue

        # Build panel for this trial
        panel = {
            "type": "panel",
            "name": f"{trial_name}_page",
            "title": "Reference image",
            "elements": [
                {
                    "type": "image",
                    "name": f"{trial_name}_ref",
                    "imageLink": f"{TRIAL_IMAGES_PATH}/{trial_name}/{reference_image_filename}",
                },
                {
                    "type": "imagepicker",
                    "name": trial_name,
                    "title": QUESTION_TITLE,
                    "isRequired": True,
                    "colCount": 2,
                    "showLabel": False,
                    "randomizeChoices": True,
                    "choices": choices,
                }
            ]
        }

        pages.append(panel)

    json_obj = {
        "questionsOnPageMode": "questionPerPage",
        "showNavigationButtons": "bottom",
        "pages": {
            "elements": pages
        }
    }

    return json_obj


if __name__ == "__main__":
    # If you want to pass the path from the command line, you can modify this part.
    survey_json = build_survey_json(TRIAL_IMAGES_PATH)

    # Print prettified JSON (only the JSON object, not the const wrapper)
    with open("trial.json", "w") as json_file:
        json.dump(survey_json, json_file, indent=4)
