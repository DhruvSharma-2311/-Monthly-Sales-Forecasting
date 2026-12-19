# Monthly Sales Forecasting – Project Report

## 1. Introduction
Sales forecasting means estimating future sales using previous sales records. In this project, I made a simple dashboard which uses monthly sales data and gives a forecast for future months.

## 2. Problem statement
A shop needs an idea about how much it may sell in coming months. If it has old monthly sales records, time series forecasting can help it make a rough estimate.

## 3. Objective
- To arrange monthly sales data properly.
- To see the trend and seasonal pattern.
- To try a few simple forecasting methods.
- To check model errors.
- To show the future forecast in a dashboard.

## 4. Dataset
The project includes a sample dataset with 60 monthly observations. It has two columns: Date and Sales. The included values are artificial sample values made for demonstration, not real company records. For an actual study, a real sales dataset should be used and its source should be mentioned.

## 5. Data preprocessing
The date column is converted into date format and sales is converted into numeric format. The records are sorted by date. Duplicate dates are removed. The data is changed to monthly frequency and missing values are filled using time interpolation.

## 6. Exploratory analysis
A line chart is used to see how sales change over time. Time series decomposition is used to show:
- Trend: the general direction of sales.
- Seasonality: a pattern that repeats over months.
- Residual: the remaining variation not explained by trend and seasonality.

## 7. Stationarity
The Augmented Dickey-Fuller (ADF) test is displayed. Its null hypothesis is that a unit root exists. A p-value below 0.05 is evidence against this null hypothesis, but it does not prove every property of stationarity.

## 8. Models used
1. Seasonal Naive: uses sales from the same month in the previous year.
2. Moving Average: uses the average of the latest three observations.
3. Holt-Winters: a method that can model trend and seasonality.

The model with the lowest validation MAE is selected. The data is split in time order into 70% training, 15% validation and 15% testing. The data is not randomly shuffled.

## 9. Evaluation
The project shows:
- MAE: average absolute forecasting error.
- RMSE: error measure that gives more weight to larger errors.
- MAPE: average absolute percentage error. It can be unsuitable when actual sales are zero or very close to zero.

The dashboard calculates the actual scores when it is run. Results depend on the dataset uploaded, so no fixed accuracy score is claimed in this report.

## 10. Deployment
The dashboard is made with Streamlit. It can run locally with `streamlit run app.py` or be deployed through Streamlit Community Cloud by uploading the project to GitHub and selecting `app.py`.

## 11. Limitations
The sample data is artificial. The model only uses past sales and does not include marketing, discounts, holidays, stock availability, weather or competitor activity. Forecasting can therefore be wrong.

## 12. Conclusion
This project helped me understand the basic steps of monthly sales forecasting. I learned how to clean date-wise data, draw graphs, compare simple forecasting models and show the results in a web dashboard. The forecast should be treated as an estimate and improved when more real data becomes available.

## 13. References
- Supplied document: *Time Series Project Guide*, especially pages 1–6.
- Streamlit documentation: https://docs.streamlit.io/
- Statsmodels documentation: https://www.statsmodels.org/
