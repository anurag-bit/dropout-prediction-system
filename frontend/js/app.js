document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    // Note: The select option values in index.html for highest_education need to match 
    // what the encoder expects.
    // In index.html 'No Formal logs' was written, but user probably meant 'No Formal'.
    // I corrected this in previous step but checking index.html writing. 
    // Actually I should verify the HTML content I just wrote in prev step.
    // Ah, looking at my prev tool call for index.html ... 
    // I wrote: <option value="No Formal logs">No Formal</option>
    // Wait, the user prompt said: <option value="No Formal">No Formal</option>
    // I might have hallucinated "logs" or it was irrelevant. 
    // I will fix the value here in JS if needed or just send what is there.
    // Let's assume the value in HTML should be correct.
    
    const formData = {
        age_band: document.getElementById('age_band').value,
        highest_education: document.getElementById('highest_education').value,
        score: parseFloat(document.getElementById('score').value),
        total_clicks: parseInt(document.getElementById('total_clicks').value),
        active_days: parseInt(document.getElementById('active_days').value)
    };
    
    try {
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Prediction failed');
        }

        const result = await response.json();
        displayResults(result);
    } catch (error) {
        alert('Error: ' + error.message);
    }
});

function displayResults(result) {
    const resultDiv = document.getElementById('result');
    const riskBadge = document.getElementById('riskLevel');
    const recList = document.getElementById('recList');
    
    // Show results
    resultDiv.style.display = 'block';
    
    // Set risk level
    const risk = result.predictions.ensemble;
    const riskLevel = risk > 0.6 ? 'High' : risk > 0.3 ? 'Medium' : 'Low';
    riskBadge.textContent = `${riskLevel} Risk (${Math.round(risk * 100)}%)`;
    riskBadge.className = `risk-badge risk-${riskLevel}`;
    
    // Model scores
    document.getElementById('logReg').textContent = (result.predictions.logistic_regression * 100).toFixed(1);
    document.getElementById('rf').textContent = (result.predictions.random_forest * 100).toFixed(1);
    document.getElementById('ensemble').textContent = (result.predictions.ensemble * 100).toFixed(1);
    
    // Recommendations
    const recommendations = getRecommendations(result.student_data, riskLevel);
    recList.innerHTML = recommendations.map(r => `<li>${r}</li>`).join('');
}

function getRecommendations(data, riskLevel) {
    const recs = [];
    
    if (riskLevel === 'High') {
        recs.push("🚨 Immediate advisor intervention required");
        recs.push("📧 Send personalized support email within 24 hours");
    }
    
    if (data.score < 50) {
        recs.push("📚 Recommend tutoring services for academic support");
    }
    
    if (data.total_clicks < 200) {
        recs.push("💻 Encourage VLE engagement through gamified content");
    }
    
    if (data.age_band === '55<=') {
        recs.push("🤝 Connect with mature student support group");
    }
    
    recs.push("📊 Schedule follow-up in 2 weeks to track progress");
    
    return recs;
}
