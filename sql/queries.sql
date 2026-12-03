-- Q1 revenue by plan
SELECT p.plan_name, SUM(r.amount_inr) AS revenue, AVG(r.amount_inr) AS avg_amount,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
JOIN subscribers s ON s.subscriber_id = r.subscriber_id
JOIN plans p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2 subscribers who never successfully recharged
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3 ranking within a city
WITH t AS (
  SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
  FROM subscribers s
  JOIN recharges r ON r.subscriber_id = s.subscriber_id
  WHERE r.status = 'success'
  GROUP BY s.subscriber_id, s.city)
SELECT subscriber_id, city, total,
  RANK()       OVER (PARTITION BY city ORDER BY total DESC) AS rnk,
  DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rnk,
  ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_num
FROM t;

-- Q4 running total for TP00010
SELECT recharge_id, recharge_date, amount_inr,
  SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;