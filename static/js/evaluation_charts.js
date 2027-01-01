/* Evaluation Chart.js visualizations comparing 32f -> 10f -> Phase A 8f models */

document.addEventListener("DOMContentLoaded", () => {
    const node = document.getElementById("eval-charts-data");
    if (!node || typeof Chart === "undefined") {
        return;
    }
    const payload = JSON.parse(node.textContent);

    Chart.defaults.font = {
        family: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif',
        size: 11,
    };

    const compCanvas = document.getElementById("modelComparisonChart");
    if (compCanvas && payload.comparison) {
        new Chart(compCanvas, {
            type: "bar",
            data: {
                labels: payload.comparison.labels,
                datasets: [
                    {
                        label: "Baseline 32-Feature RMSE (%)",
                        data: payload.comparison.rmse_32,
                        backgroundColor: "rgba(165, 175, 170, 0.60)",
                        borderRadius: 4,
                    },
                    {
                        label: "Baseline 10-Feature RMSE (%)",
                        data: payload.comparison.rmse_10,
                        backgroundColor: "rgba(189, 99, 47, 0.72)",
                        borderRadius: 4,
                    },
                    {
                        label: "Phase A 8-Feature RMSE (%)",
                        data: payload.comparison.rmse_8,
                        backgroundColor: "rgba(36, 92, 69, 0.90)",
                        borderRadius: 4,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { beginAtZero: true, title: { display: true, text: "Test RMSE (%)" } },
                },
            },
        });
    }

    const impCanvas = document.getElementById("featureImportanceChart");
    if (impCanvas && payload.importances) {
        new Chart(impCanvas, {
            type: "bar",
            data: {
                labels: payload.importances.labels,
                datasets: [
                    {
                        label: "Validation RMSE Increase",
                        data: payload.importances.values,
                        backgroundColor: "rgba(189, 99, 47, 0.85)",
                        borderRadius: 4,
                    },
                ],
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { beginAtZero: true, title: { display: true, text: "Permutation Importance" } },
                },
            },
        });
    }
});
