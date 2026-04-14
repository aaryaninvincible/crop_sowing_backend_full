document.getElementById('sensorForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    // Gather form data
    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());

    // Convert numeric fields
    data.temperature = parseFloat(data.temperature);
    data.humidity = parseFloat(data.humidity);
    data.soil_moisture = parseFloat(data.soil_moisture);
    data.rainfall = parseFloat(data.rainfall);
    data.wind_speed = parseFloat(data.wind_speed);
    data.solar_radiation = parseFloat(data.solar_radiation);
    data.latitude = parseFloat(data.latitude);
    data.longitude = parseFloat(data.longitude);

    // Hide previous results/errors
    document.getElementById('result').classList.add('hidden');
    document.getElementById('error').classList.add('hidden');

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Server error');
        }

        const result = await response.json();

        // Display result
        document.getElementById('recDate').textContent = result.recommended_date;
        document.getElementById('riskLevel').textContent = result.risk_level;
        document.getElementById('confidence').textContent = result.confidence;
        document.getElementById('explanation').textContent = result.explanation;

        document.getElementById('result').classList.remove('hidden');
    } catch (error) {
        document.getElementById('error').textContent = 'Error: ' + error.message;
        document.getElementById('error').classList.remove('hidden');
    }
});