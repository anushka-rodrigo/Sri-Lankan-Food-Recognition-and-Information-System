# Nutrition methodology

All rows use a 100 g cooked edible reference. `carbs_g` includes dietary fiber. Display `N/A` as unavailable.

- `reported` identifies a published composition profile. The Sri Lankan study calculated its cooked-food profiles from recipes. Digestible carbohydrate and fiber were added to express total carbohydrate.
- `estimated` identifies an approximate reference normalized from another portion or calculated from ingredients with an assumed cooked yield. It also covers estimates combining separate references.
- `unknown` is reserved for rows without a usable nutrition profile.

### Plain Dosa

The Sri Lanka Ministry of Health lists 80 kcal per 50 g dosai. The lookup keeps that local energy reference at 160 kcal per 100 g. The guideline provides no macro breakdown for this entry.

The four formerly unavailable fields use [NutriLife Calc, plain dosa](https://www.nutrilifecalc.com/foods/dosa) per 100 g. Protein is 4 g, total carbohydrate is 28 g (including 1.5 g fibre) and fat is 4 g. This second source lists 168 kcal. The two sources describe different reference preparations, so the numbers should not be treated as one measured profile. The row remains `estimated`. A same-recipe estimate would require the cooked batch weight and retained oil.

### Other estimates

Idli uses the Indian Nutrient Databank ASC144 reference. Parata assumes a 400 g cooked batch and 15 g retained oil. Chicken Kottu assumes a 1,250 g cooked batch and uses the Parata profile as a layered-roti proxy. The lookup lists the ingredients, reference links and yield assumptions. Measured cooked yields would improve these estimates.
