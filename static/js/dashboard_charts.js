/* Clean Chart.js visualizations for Dashboard and Dataset Overview */

document.addEventListener("DOMContentLoaded", () => {
    const dataNode = document.getElementById("charts-data");
    if (!dataNode || typeof Chart === "undefined") {
        return;
    }

    const payload = JSON.parse(dataNode.textContent);

    Chart.defaults.font = {
        family: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif',
        size: 11,
    };
    Chart.defaults.color = "#54655c";

    // Dashboard Chart 1: Soil Moisture vs Agronomic Thresholds (Italy)
    const moistureCanvas = document.getElementById("sectorMoistureChart");
    if (moistureCanvas && payload.sector_moisture) {
        const sm = payload.sector_moisture;
        new Chart(moistureCanvas, {
            type: "bar",
            data: {
                labels: sm.labels,
                datasets: [
                    {
                        label: "Observed Mean (%)",
                        data: sm.mean,
                        backgroundColor: "rgba(57, 179, 224, 0.80)",
                        borderRadius: 5,
                    },
                    {
                        label: "MADP Trigger (%)",
                        data: sm.madp,
                        type: "line",
                        borderColor: "#bd632f",
                        backgroundColor: "#bd632f",
                        borderWidth: 2,
                        tension: 0.2,
                    },
                    {
                        label: "Field Capacity (%)",
                        data: sm.fc,
                        type: "line",
                        borderColor: "#163a2c",
                        backgroundColor: "#163a2c",
                        borderDash: [5, 4],
                        borderWidth: 2,
                        tension: 0.2,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { beginAtZero: true, max: 105, title: { display: true, text: "Moisture (%)" } },
                },
            },
        });
    }

    // Dashboard Chart 2: Marrakech Monthly FAO-56 ET0 vs Rainfall (Morocco)
    const monthlyCanvas = document.getElementById("moroccoMonthlyChart");
    if (monthlyCanvas && payload.morocco_monthly) {
        const mm = payload.morocco_monthly;
        new Chart(monthlyCanvas, {
            type: "bar",
            data: {
                labels: mm.labels,
                datasets: [
                    {
                        label: "Monthly ET0 (mm)",
                        data: mm.eto_mm,
                        backgroundColor: "rgba(189, 99, 47, 0.80)",
                        borderRadius: 4,
                    },
                    {
                        label: "Monthly Rainfall (mm)",
                        data: mm.rain_mm,
                        backgroundColor: "rgba(36, 92, 69, 0.80)",
                        borderRadius: 4,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { beginAtZero: true, title: { display: true, text: "mm / month" } },
                },
            },
        });
    }

    // Dataset Overview Chart 1: Sector Sample Coverage & Events (Italy)
    const coverageCanvas = document.getElementById("sectorCoverageChart");
    if (coverageCanvas && payload.sector_coverage) {
        const sc = payload.sector_coverage;
        new Chart(coverageCanvas, {
            type: "bar",
            data: {
                labels: sc.labels,
                datasets: [
                    {
                        label: "Published Preprocessed Rows",
                        data: sc.preprocessed_rows,
                        backgroundColor: "rgba(36, 92, 69, 0.82)",
                        borderRadius: 5,
                        yAxisID: "y",
                    },
                    {
                        label: "Irrigation Events",
                        data: sc.irrigation_events,
                        backgroundColor: "rgba(189, 99, 47, 0.85)",
                        borderRadius: 4,
                        yAxisID: "y1",
                    },
                    {
                        label: "Fertigations",
                        data: sc.fertigation_events,
                        backgroundColor: "rgba(82, 121, 111, 0.65)",
                        borderRadius: 4,
                        yAxisID: "y1",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { type: "linear", position: "left", beginAtZero: true, title: { display: true, text: "Rows" } },
                    y1: { type: "linear", position: "right", beginAtZero: true, grid: { drawOnChartArea: false }, title: { display: true, text: "Events" } },
                },
            },
        });
    }

    // Dataset Overview Chart 2: Marrakech Annual Rainfall & Mean Temp (Morocco)
    const annualCanvas = document.getElementById("moroccoAnnualChart");
    if (annualCanvas && payload.morocco_annual) {
        const ma = payload.morocco_annual;
        new Chart(annualCanvas, {
            type: "bar",
            data: {
                labels: ma.labels,
                datasets: [
                    {
                        label: "Annual Rainfall (mm)",
                        data: ma.rain_mm,
                        backgroundColor: "rgba(57, 148, 194, 0.78)",
                        borderRadius: 5,
                        yAxisID: "y",
                    },
                    {
                        label: "Mean Temp (°C)",
                        data: ma.temp_c,
                        type: "line",
                        borderColor: "#bd632f",
                        backgroundColor: "#bd632f",
                        borderWidth: 2.5,
                        pointRadius: 4,
                        tension: 0.25,
                        yAxisID: "y1",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { type: "linear", position: "left", beginAtZero: true, title: { display: true, text: "Rain (mm/yr)" } },
                    y1: { type: "linear", position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Temp (°C)" } },
                },
            },
        });
    }
});
