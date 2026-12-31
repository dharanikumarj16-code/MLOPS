const res = await fetch("https://mlops-chi-nine.vercel.app/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    num__distance_km: 0.05,
    num__scheduled_mins: -0.43,
    num__dep_hour: -0.43,
    num__day_of_week: 1.41,
    num__rain_mm: 3.62,
    num__hist_speed_kmph: -0.62,
    cat__bus_type_express: 0,
    cat__bus_type_sleeper: 1,
    cat__bus_type_standard: 0,
    cat__route_id_CHN_CBE: 0,
    cat__route_id_MDU_CBE: 0,
    cat__route_id_VPM_CBE: 1,
  }),
});
const data = await res.json();
console.log(data);