# Training-only 20-row hand-check review

These are 20 deterministic random items sampled only from the 300 training rows (`random.Random(0)`). Gold and parsed predictions come from the existing Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct training JSONL outputs. This review does not alter the frozen parser, router, thresholds, or held-out test results.

Please flag any row whose parsed answer or gold comparison looks wrong. This checkout does not record a correction decision yet.

## 1. item_id 5004

**Question:** Miss Adamson has four classes with 20 students each. She makes a study guide for her class and uses 5 sheets of paper per student. How many sheets of paper will she use for all of her students?

**Gold:** 400.0
**Weak parsed answer:** 400.0 (fallback; correct)
**Strong parsed answer:** 400.0 (boxed; correct)

## 2. item_id 5510

**Question:** Karl, Ryan, and Ben are fond of collecting stickers. Karl has 25 stickers. Ryan has 20 more stickers than Karl. Ben has 10 fewer stickers than Ryan. They placed all their stickers in one sticker book. How many stickers did they place altogether?

**Gold:** 105.0
**Weak parsed answer:** 105.0 (boxed; correct)
**Strong parsed answer:** 105.0 (boxed; correct)

## 3. item_id 573

**Question:** Bert was able to sell 8 toy phones for $18 each, while Tory was able to sell 7 toy guns for $20 each. How much more did Bert earn than Tory?

**Gold:** 4.0
**Weak parsed answer:** 4.0 (boxed; correct)
**Strong parsed answer:** 4.0 (boxed; correct)

## 4. item_id 3445

**Question:** At the burger hut, you can buy a burger for $5, french fries for $3, and a soft drink for $3.  If you order a special burger meal, you get all 3 of these food items for $9.50. A kid’s burger is $3, a kid’s french fries are $2, and a kid's juice box is $2.  They also have a kids meal of all 3 kids' food items for $5. Mr. Parker buys 2 burger meals for his wife and himself.  He also buys 2 burger meals and 2 kid's meals for his 4 children.  How much money does Mr. Parker save by buying the 6 meals versus buying the individual food items?

**Gold:** 10.0
**Weak parsed answer:** 7.0 (boxed; wrong)
**Strong parsed answer:** 48.0 (hash; wrong)

## 5. item_id 6693

**Question:** John's hair grows 1.5 inches every month.  Every time it gets to 9 inches long he cuts it down to 6 inches.  A haircut costs $45 and he gives a 20% tip.  How much does he spend on haircuts a year?

**Gold:** 324.0
**Weak parsed answer:** 108.0 (boxed; wrong)
**Strong parsed answer:** 324.0 (boxed; correct)

## 6. item_id 6460

**Question:** Brian has the same percentage of white stones and black stones in his collection of 100 stones as he does of grey stones and green stones in a separate collection. He has 40 grey stones and 60 green stones. How many white stones does Brian have if he has more white stones than black ones?

**Gold:** 60.0
**Weak parsed answer:** 100.0 (boxed; wrong)
**Strong parsed answer:** 40.0 (boxed; wrong)

## 7. item_id 5252

**Question:** A survey was conducted by a school to the parents about their children's online class experience. Fifteen percent of the respondents rated Excellent; 60% rated Very Satisfactory; 80% of the remaining respondents rated Satisfactory and the rest rated Needs Improvement. If 120 parents answered the survey, how many of them rated Needs Improvement?

**Gold:** 6.0
**Weak parsed answer:** 6.0 (boxed; correct)
**Strong parsed answer:** 6.0 (boxed; correct)

## 8. item_id 4043

**Question:** John buys 3 puzzles.  The first puzzle has 1000 pieces.  The second and third puzzles have the same number of pieces and each has 50% more pieces.  How many total pieces are all the puzzles?

**Gold:** 4000.0
**Weak parsed answer:** 4000.0 (boxed; correct)
**Strong parsed answer:** 4000.0 (boxed; correct)

## 9. item_id 6286

**Question:** 3000 bees hatch from the queen's eggs every day. If a queen loses 900 bees every day, how many total bees are in the hive (including the queen) at the end of 7 days if at the beginning the queen had 12500 bees?

**Gold:** 27201.0
**Weak parsed answer:** 27200.0 (fallback; wrong)
**Strong parsed answer:** 27200.0 (boxed; wrong)

## 10. item_id 4718

**Question:** James writes from 1 PM to 4 PM every night.  He can write 5 pages per hour.  How many weeks will it take to finish his 735-page book?

**Gold:** 7.0
**Weak parsed answer:** 5.25 (boxed; wrong)
**Strong parsed answer:** 7.0 (boxed; correct)

## 11. item_id 7452

**Question:** Gwen received a $900 bonus at work and decided to invest this money in the stock market.  She spent one-third of her bonus on stock A, one-third on stock B, and the remaining one-third on stock C.   After one year, stock A and stock B had doubled in value, while stock C had lost half of its value.  At the end of the year, how much were Gwen's stocks worth, in dollars?

**Gold:** 1350.0
**Weak parsed answer:** 1350.0 (boxed; correct)
**Strong parsed answer:** 1350.0 (boxed; correct)

## 12. item_id 2725

**Question:** Tenisha had 40 dogs that she kept at home as pets. If 60% of them are female, and 3/4 of the female gives birth to 10 puppies each, calculate the total number of puppies that Tenisha remains with after donating 130 puppies to the church.

**Gold:** 50.0
**Weak parsed answer:** 50.0 (fallback; correct)
**Strong parsed answer:** 50.0 (boxed; correct)

## 13. item_id 6648

**Question:** Donna bought 3 times as many pencils as Marcia did. Marcia bought double the number of pencils as Cindi did. How many pencils did Donna and Marcia buy altogether if Cindi spent $30 on $0.50 pencils?

**Gold:** 480.0
**Weak parsed answer:** 480.0 (boxed; correct)
**Strong parsed answer:** 480.0 (boxed; correct)

## 14. item_id 1675

**Question:** A lorry is 500 pounds when empty. What will its weight be if it's loaded with 20 bags of apples, each weighing 60 pounds?

**Gold:** 1700.0
**Weak parsed answer:** 1700.0 (boxed; correct)
**Strong parsed answer:** 1700.0 (boxed; correct)

## 15. item_id 3852

**Question:** John has to replace the ball bearings for machines he works with.  He has 10 machines and they take 30 ball bearings each.  It normally costs $1 per ball bearing but right now there is a sale where they are only $.75.  Also since he is buying in bulk he gets a further 20% discount.  How much money did he save by buying them all during the sale rather than 1 at a time?

**Gold:** 120.0
**Weak parsed answer:** 75.0 (boxed; wrong)
**Strong parsed answer:** 120.0 (boxed; correct)

## 16. item_id 1144

**Question:** Michael has two brothers. His oldest brother is 1 year older than twice Michael's age when Michael was a year younger. His younger brother is 5 years old, which is a third of the age of the older brother. What is their combined age?

**Gold:** 28.0
**Weak parsed answer:** 28.0 (boxed; correct)
**Strong parsed answer:** 28.0 (boxed; correct)

## 17. item_id 3267

**Question:** Caleb is baking a birthday cake for his grandfather. His grandfather is turning 79 years old. Caleb puts three colors of candles on the cake. He puts one candle for each year for his grandfather. He puts 27 yellow candles, 14 red candles and the rest are blue candles. How many blue candles did he use?

**Gold:** 38.0
**Weak parsed answer:** 50.0 (fallback; wrong)
**Strong parsed answer:** 38.0 (boxed; correct)

## 18. item_id 6863

**Question:** A lumberjack is chopping down trees so he can sell firewood. Each tree he chops produces 4 logs each, and each log is then chopped into 5 pieces of firewood. If the lumberjack has chopped 500 pieces of firewood, how many trees did he chop down?

**Gold:** 25.0
**Weak parsed answer:** 25.0 (boxed; correct)
**Strong parsed answer:** 25.0 (boxed; correct)

## 19. item_id 1792

**Question:** Marta is arranging floral centerpieces for a reception party.  Each arrangement needs to have 8 roses,12 daisies, 3 snapdragons and twice as many lilies.  The reception will have 10 tables.  How many flowers will she need in total to fill this order?

**Gold:** 290.0
**Weak parsed answer:** 490.0 (boxed; wrong)
**Strong parsed answer:** 290.0 (boxed; correct)

## 20. item_id 4161

**Question:** Mr. Wells has a garden of flowers with 50 rows. If each row has 400 flowers and Mr. Wells cuts 60% of the flowers, how many flowers are remaining in the garden?

**Gold:** 8000.0
**Weak parsed answer:** 8000.0 (fallback; correct)
**Strong parsed answer:** 8000.0 (boxed; correct)
