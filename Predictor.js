import React, { useState } from "react";
import axios from "axios";
import "./App.css"; // Import CSS for styling

const Predictor = () => {
  const [sentence, setSentence] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState(null);

  const handlePredict = async () => {
    try {
      setError(null);
      const response = await axios.post("http://localhost:5000/predict", { sentence });
      setPrediction(response.data);
    } catch (err) {
      setError("Error fetching prediction. Make sure the server is running.");
    }
  };

  return (
    <div className="container">
      {/* Header with Toyota Logo */}
      <header className="header">
        <img src="/toyota-logo.jpg" alt="Toyota Logo" className="logo" />
        <h1>Defect Predictor</h1>
      </header>

      {/* Main Content */}
      <div className="predictor-box">
        <input
          type="text"
          value={sentence}
          onChange={(e) => setSentence(e.target.value)}
          placeholder="Enter defect description"
          className="input-box"
        />
        <button onClick={handlePredict} className="predict-btn">
          Predict
        </button>

        {error && <p className="error-text">{error}</p>}

        {prediction && (
          <div className="result-box">
            <p><strong>Category:</strong> {prediction.category}</p>
            <p><strong>Severity:</strong> {prediction.severity}</p>
            <p><strong>Recommended Supervisor:</strong> {prediction.supervisor}</p>
            <p><strong>Estimated Downtime:</strong> {prediction.downtime} minutes</p>
            <p><strong>Summary:</strong> {prediction.summary}</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default Predictor;
