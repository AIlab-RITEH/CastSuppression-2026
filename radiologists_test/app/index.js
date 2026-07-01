const results = [];

function downloadJson(filename, obj) {
  const jsonText = JSON.stringify(obj, null, 2);
  const blob = new Blob([jsonText], { type: "application/json" });
  const url = URL.createObjectURL(blob);

  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();

  URL.revokeObjectURL(url);
}

const survey = new Survey.Model(json);

survey.onAfterRenderQuestion.add((sender, options) => {
  if (options.question.getType() === "imagepicker") {
    options.question.choicesOrder = "random";
  }
});

// When the survey completes, store results and show the download button
survey.onComplete.add((sender) => {
  results.push({
    submittedAt: new Date().toISOString(),
    data: sender.data,
  });

  const bar = document.getElementById("downloadBar");
  if (bar) bar.style.display = "block";
});

survey.render(document.getElementById("surveyElement"));

// Wire the download button
const downloadBtn = document.getElementById("downloadBtn");
if (downloadBtn) {
  downloadBtn.addEventListener("click", () => {
    // If user clicks before completion, force completion first
    if (!survey.isCompleted) survey.doComplete();

    downloadJson("survey-results.json", results);
  });
}