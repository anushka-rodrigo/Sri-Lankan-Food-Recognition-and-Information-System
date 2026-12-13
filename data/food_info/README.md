# Sri Lankan food lookup

The app reads [food_lookup.csv](data/food_lookup.csv), with one row per class. Join on the exact case-sensitive `class_name` and show `display_name` to users. If a training or inference pipeline uses the cleaning notebook's folder labels, map them at the prediction boundary.

| Cleaned folder label | Lookup class_name |
| --- | --- |
| dosa | Dosa |
| hoppers | Hoppers |
| idli | Idli |
| kottu | Kottu |
| milk_rice | Milk Rice |
| paratha | Parata |
| pittu | Pittu |
| rice | Rice |
| string_hoppers | String Hoppers |

Nutrition is per 100 g of the cooked reference dish. Ingredient quantities describe the recipe batch. See the [nutrition methodology](explanations/Nutrition_Methodology.md), [recipe notes](explanations/Recipe_Data_Notes.md), and [source credits](explanations/sources_credits.csv).

## Food lookup review

This revision updates [the application dataset](data/food_lookup.csv). The table below records the differences from the previous lookup and why they matter. The separate Excel workbook is unchanged.

| Dish | Fields changed | Reason |
| --- | --- | --- |
| Dosa | Ingredients, steps, protein, total carbohydrate, fat, fibre and source | Use the recipe's poha measure and fermentation sequence. Replace four unavailable entries with plain-dosa estimates and record the separate calorie reference. |
| Hoppers | Steps | Ferment the paste before adding sugar and coconut milk. Rest the batter before salting it. |
| Idli | None | The reference batch uses 60 g rice and 20 g dal. The steaming time and rounded nutrition values remain consistent with the cited references. |
| Kottu | Steps | Add chicken and gravy before scrambling the eggs, then toss in the roti last. This keeps the order consistent with the adapted recipe. |
| Milk Rice | Ingredients and steps | Specify Kekulu rice and thick coconut milk. Divide the salt between the rice and coconut milk and combine while hot. |
| Parata | Ingredients and steps | Separate oil used in cooking from the estimated amount retained. Add kneading and resting times for stretchable dough. |
| Pittu | Steps | Start the 5-8 minute steaming interval when steam reaches the top of the mould. |
| Rice | Ingredients | Reduce water by 2 tablespoons per cup to account for moisture left after rinsing. Adjust for the rice and pot. |
| String Hoppers | Ingredients and steps | Specify string-hopper flour, lukewarm water adjusted to the dough and a 5-6 minute steaming guide. |

### Verification and limits

- Compared the nine rows by class name. The CSV header, class keys, display names, serving descriptions, 100 g basis, calories and status labels are unchanged. Only Dosa gained nutrient values.
- Checked Hoppers, Milk Rice, Pittu, Rice and String Hoppers against [Opatha et al., Appendix A](https://doi.org/10.1016/j.jfca.2025.107230). Total carbohydrate includes fibre. For example, Hoppers has 30.62 g digestible carbohydrate plus 0.19 g fibre, giving 30.81 g total carbohydrate.
- Checked Idli against the rounded 25 g serving data and reproduced the Kottu calculation with the assumed 1,250 g yield. Parata and Kottu still depend on preparation and yield assumptions. See [nutrition methodology](explanations/Nutrition_Methodology.md) for details.
- Checked the ingredient lists and numbered methods against the references linked in each row. These are reference preparations. No batches were cooked, weighed or laboratory-tested during this review.

For future checks, compare the CSV with the previous version by field. Require one row for each class above, populated recipe fields, consecutive step numbers and a source for each estimate. Preserve unavailable values as `N/A`. Only record zero when a source supports it.
