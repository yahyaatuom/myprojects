numbers = [2,4,6,8]
result = []

for i in range(len(numbers)):
    if i % 2 == 0:
        result.append(numbers[i] + i)
    else:
        result.append(numbers[i] - i)

print(result)